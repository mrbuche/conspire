use crate::{
    constitutive::solid::elastic::Elastic,
    domain::feti::block::element::{
        DecomposableElements, ElementSystem, ElementSystems, LocalElements, positions,
    },
    fem::{
        ElementModelError, NodalCoordinates,
        block::{
            Block,
            element::{FiniteElementError, solid::elastic::ElasticFiniteElement},
        },
    },
    math::TensorRank1,
};

impl<C, F, const G: usize, const N: usize, const P: usize, R> DecomposableElements
    for Block<C, F, G, 3, N, P, R>
where
    C: Elastic,
    F: ElasticFiniteElement<C, G, 3, N, P>,
{
    fn element_systems(
        &self,
        nodal_coordinates: &NodalCoordinates<3>,
    ) -> Result<ElementSystems, ElementModelError> {
        let elements = self
            .connectivity()
            .iter()
            .zip(self.elements())
            .map(|(nodes, element)| {
                let coordinates = Self::element_coordinates(nodal_coordinates, nodes);
                let forces = element.nodal_forces(self.constitutive_model(), &coordinates)?;
                let stiffnesses =
                    element.nodal_stiffnesses(self.constitutive_model(), &coordinates)?;
                Ok::<_, FiniteElementError>(ElementSystem::pack(
                    nodes.to_vec(),
                    |a, i| forces[a][i].value(),
                    |a, b, i, j| stiffnesses[a][b][i][j].value(),
                ))
            })
            .collect::<Result<Vec<_>, _>>()
            .map_err(|error| ElementModelError::upstream(error, self))?;
        Ok(ElementSystems {
            positions: positions(nodal_coordinates),
            elements,
        })
    }
}

impl<C, F, const G: usize, const N: usize, const P: usize, R> LocalElements
    for Block<C, F, G, 3, N, P, R>
where
    C: Elastic,
    F: ElasticFiniteElement<C, G, 3, N, P>,
{
    fn number_of_elements(&self) -> usize {
        self.elements().len()
    }
    fn element_nodes(&self, element: usize) -> Vec<usize> {
        self.connectivity()[element].to_vec()
    }
    fn element_system_at(
        &self,
        element: usize,
        coordinates: &[[f64; 3]],
    ) -> Result<ElementSystem, ElementModelError> {
        let nodes = &self.connectivity()[element];
        let current = coordinates
            .iter()
            .map(|&coordinate| TensorRank1::from(coordinate))
            .collect();
        let forces = self.elements()[element]
            .nodal_forces(self.constitutive_model(), &current)
            .map_err(|error| ElementModelError::upstream(error, self))?;
        let stiffnesses = self.elements()[element]
            .nodal_stiffnesses(self.constitutive_model(), &current)
            .map_err(|error| ElementModelError::upstream(error, self))?;
        Ok(ElementSystem::pack(
            nodes.to_vec(),
            |a, i| forces[a][i].value(),
            |a, b, i, j| stiffnesses[a][b][i][j].value(),
        ))
    }
}

#[cfg(test)]
mod test;
