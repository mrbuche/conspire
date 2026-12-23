use crate::{
    domain::{
        Model, NodalReferenceCoordinates,
        nodal::node::Node,
        nodal_coordinates,
        qmm::{Basis, InnerProducts, block::Block},
        solid::NodalForcesSolid,
    },
    geometry::mesh::Mesh,
    math::{Current, Quantity, Scalar, TensorRank1},
    mechanics::Traction,
    units::{Length, Stress, Volume},
};

/// The seeds of a basis, by their spacing and how many spacings their support reaches.
#[derive(Clone, Copy, Debug)]
pub struct Support {
    /// The diameter of the hard spheres that pack the seeds.
    pub spacing: Quantity<Length>,
    /// The radius of the support of each function, in spacings.
    pub reach: Scalar,
}

/// The volume of each quadrature point, and the inner products of the functions.
type Measure = (Vec<Quantity<Volume>>, InnerProducts<Volume>);

/// Seeds and quadrature points that discretize the solution over a fine mesh.
#[derive(Clone, Debug)]
pub struct Discretization<const D: usize = 3> {
    /// The reference coordinates of the seeds, which are the nodes of the discretization.
    pub(super) coordinates: NodalReferenceCoordinates<D>,
    /// The approximation functions, one for each seed, on the nodes of the fine mesh.
    pub(super) basis: Basis,
    /// The quadrature points, each with its volume and the gradients of the functions it sees.
    points: Vec<Node<D>>,
    /// The integrals of the products of the functions, from which the masses come.
    inner_products: InnerProducts<Volume>,
    /// The depth that a mesh in two dimensions is extruded to.
    pub(super) thickness: Option<Quantity<Length>>,
}

impl<const D: usize> Discretization<D> {
    /// Linear-reproducing approximation functions at the seeds of one packing,
    /// with the gradients projected onto the functions of a second, finer packing,
    /// where the measure gives the volume of each quadrature point and the inner products.
    fn assemble(
        mesh: &Mesh<D>,
        approximation: Support,
        quadrature: Support,
        seed: u64,
        threads: usize,
        measure: impl FnOnce(&Basis, &Basis) -> Result<Measure, &'static str>,
    ) -> Result<Self, &'static str> {
        let basis = |support: Support, seed| {
            let seeds = mesh.sample(support.spacing, seed);
            let radius = support.spacing * support.reach;
            mesh.reproducing_basis(&seeds, radius, 1, threads)
                .map(|basis| (seeds, basis))
        };
        let (seeds, approximation) = basis(approximation, seed)?;
        let (_, quadrature) = basis(quadrature, seed + 1)?;
        let (weights, inner_products) = measure(&approximation, &quadrature)?;
        let gradients = mesh.projected_gradients(&approximation, &quadrature)?;
        let points = weights
            .into_iter()
            .zip(gradients.values)
            .map(|(weight, entries)| {
                let (neighbors, gradient_vectors) = entries.into_iter().unzip();
                Node::new(weight, neighbors, gradient_vectors)
            })
            .collect();
        let coordinates = seeds
            .iter()
            .map(|&seed| mesh.coordinates()[seed].clone())
            .collect();
        Ok(Self {
            coordinates: nodal_coordinates(coordinates),
            basis: approximation,
            points,
            inner_products,
            thickness: None,
        })
    }
    pub fn coordinates(&self) -> &NodalReferenceCoordinates<D> {
        &self.coordinates
    }
    pub fn model<C>(self, constitutive_model: C) -> Model<Block<C, (), D>, D> {
        let coordinates = self.coordinates.clone();
        ((constitutive_model, self).into(), coordinates).into()
    }
    pub(crate) fn into_parts(self) -> (Vec<Node<D>>, InnerProducts<Volume>) {
        (self.points, self.inner_products)
    }
}

impl Discretization {
    /// The discretization of a mesh of tetrahedra.
    pub fn new(
        mesh: &Mesh<3>,
        approximation: Support,
        quadrature: Support,
        seed: u64,
        threads: usize,
    ) -> Result<Self, &'static str> {
        Self::assemble(
            mesh,
            approximation,
            quadrature,
            seed,
            threads,
            |approximation, quadrature| {
                Ok((
                    mesh.integrals(quadrature)?,
                    mesh.inner_products(approximation)?,
                ))
            },
        )
    }
    pub fn traction(
        &self,
        mesh: &Mesh<3>,
        faces: &[Vec<usize>],
        traction: &Traction,
    ) -> Result<NodalForcesSolid<3>, &'static str> {
        Ok(mesh
            .face_integrals(&self.basis, faces)?
            .into_iter()
            .map(|area| traction * area)
            .collect())
    }
}

impl Discretization<2> {
    /// The discretization of a mesh of triangles extruded to a thickness, for plane strain.
    pub fn extruded(
        mesh: &Mesh<2>,
        thickness: Quantity<Length>,
        approximation: Support,
        quadrature: Support,
        seed: u64,
        threads: usize,
    ) -> Result<Self, &'static str> {
        if thickness.is_nan() || thickness <= Quantity::default() {
            return Err("the thickness must be positive");
        }
        let discretization = Self::assemble(
            mesh,
            approximation,
            quadrature,
            seed,
            threads,
            |approximation, quadrature| {
                let weights = mesh
                    .integrals(quadrature)?
                    .into_iter()
                    .map(|area| area * thickness)
                    .collect();
                let inner_products = mesh
                    .inner_products(approximation)?
                    .into_iter()
                    .map(|row| {
                        row.into_iter()
                            .map(|(function, area)| (function, area * thickness))
                            .collect()
                    })
                    .collect();
                Ok((weights, inner_products))
            },
        )?;
        Ok(Self {
            thickness: Some(thickness),
            ..discretization
        })
    }
    /// The nodal forces of a traction on edges of the mesh, through the thickness.
    pub fn traction(
        &self,
        mesh: &Mesh<2>,
        faces: &[Vec<usize>],
        traction: &TensorRank1<2, Current, Stress>,
    ) -> Result<NodalForcesSolid<2>, &'static str> {
        let thickness = self
            .thickness
            .expect("an extruded discretization has a thickness");
        Ok(mesh
            .face_integrals(&self.basis, faces)?
            .into_iter()
            .map(|length| traction * (length * thickness))
            .collect())
    }
}
