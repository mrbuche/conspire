use crate::{
    constitutive::{
        diffusion::{Diffusion, Diffusive},
        multiphysics::ThermoelasticThermalConduction,
        solid::{
            PlaneStrain, elastic::Elastic, elastic_hyperviscous::ElasticHyperviscous,
            hyperelastic::Hyperelastic, hyperviscoelastic::Hyperviscoelastic,
            viscoelastic::Viscoelastic,
        },
    },
    domain::item::{
        diffusion::DiffusionItem,
        lumped::{LumpedItem, VolumeItem},
        solid::{
            SolidItem, elastic::ElasticItem, elastic_hyperviscous::ElasticHyperviscousItem,
            hyperelastic::HyperelasticItem, hyperviscoelastic::HyperviscoelasticItem,
            viscoelastic::ViscoelasticItem,
        },
    },
    fem::element::{
        Element, FiniteElement, FiniteElementError, IntegrationWeights, ParametricCoordinate,
        ParametricCoordinates, ParametricReference, ShapeFunctions, ShapeFunctionsGradients,
        diffusion::{DiffusiveFiniteElement, ElementGradients, ElementNodalFields},
        multiphysics::solid_thermal::{
            ElementNodalForcesSolidThermal, ElementNodalHeatingStiffnessesSolidThermal,
            ElementNodalHeatingsSolidThermal, ElementNodalStiffnessesSolidThermal,
            SolidThermalFiniteElement,
            thermoelastic_thermal_conduction::{
                rates::ThermoelasticThermalConductionRateFiniteElement,
                steady::ThermoelasticThermalConductionFiniteElement,
            },
        },
        planar::{
            M, Planar, PlanarElementNodalCoordinates, PlanarElementNodalDampingsSolid,
            PlanarElementNodalForcesSolid, PlanarElementNodalStiffnessesSolid,
            PlanarElementNodalVelocities,
        },
        solid::mass::{
            ConsistentMass, ElementNodalMasses, IntegrationDensities, MassFiniteElement,
            RowSumLumping,
        },
        thermal::{
            ElementNodalTemperatures,
            capacity::{
                ElementNodalHeatCapacities, HeatCapacityFiniteElement, IntegrationHeatCapacities,
            },
        },
    },
    math::{Current, Quantity, ScalarList, TensorRank1List},
    mechanics::{DeformationGradientList, DeformationGradientRateList, ReferenceCoordinate},
    units::{Density, Energy, Length, Power, Velocity, Volume, VolumetricHeatCapacity},
};

impl<const G: usize, const N: usize, const O: usize, const P: usize> FiniteElement<G, M, N, P>
    for Planar<G, N, O>
where
    Element<2, G, N, O>: FiniteElement<G, M, N, P>,
{
    fn integration_points() -> ParametricCoordinates<G, M> {
        Element::<2, G, N, O>::integration_points()
    }
    fn integration_weights(&self) -> &IntegrationWeights<G, Volume> {
        Element::integration_weights(&self.element)
    }
    fn parametric_reference() -> ParametricReference<M, N> {
        Element::<2, G, N, O>::parametric_reference()
    }
    fn parametric_weights() -> ScalarList<G> {
        Element::<2, G, N, O>::parametric_weights()
    }
    fn shape_functions(parametric_coordinate: ParametricCoordinate<M>) -> ShapeFunctions<P> {
        Element::<2, G, N, O>::shape_functions(parametric_coordinate)
    }
    fn shape_functions_gradients(
        parametric_coordinate: ParametricCoordinate<M>,
    ) -> ShapeFunctionsGradients<M, P> {
        Element::<2, G, N, O>::shape_functions_gradients(parametric_coordinate)
    }
}

impl<const G: usize, const N: usize> RowSumLumping for Planar<G, N, 1> where
    Element<2, G, N, 1>: RowSumLumping
{
}

impl<const G: usize, const M: usize, const N: usize, const O: usize, const P: usize>
    MassFiniteElement<G, M, N, P> for Planar<G, N, O>
where
    Self: FiniteElement<G, M, N, P> + ConsistentMass,
    Element<2, G, N, O>: MassFiniteElement<G, M, N, P>,
{
    fn nodal_masses(&self, densities: &IntegrationDensities<G>) -> ElementNodalMasses<P> {
        Element::nodal_masses(&self.element, densities)
    }
}

impl<const G: usize, const N: usize, const O: usize> LumpedItem<Density> for Planar<G, N, O>
where
    Element<2, G, N, O>: LumpedItem<Density>,
{
    type Coordinates = <Element<2, G, N, O> as LumpedItem<Density>>::Coordinates;
    type Properties = <Element<2, G, N, O> as LumpedItem<Density>>::Properties;
    type Lumped = <Element<2, G, N, O> as LumpedItem<Density>>::Lumped;
    fn nodal_lumped(
        &self,
        densities: &Self::Properties,
        coordinates: &Self::Coordinates,
    ) -> Self::Lumped {
        Element::nodal_lumped(&self.element, densities, coordinates)
    }
}

impl<const G: usize, const N: usize, const O: usize> LumpedItem<VolumetricHeatCapacity>
    for Planar<G, N, O>
where
    Element<2, G, N, O>: LumpedItem<VolumetricHeatCapacity>,
{
    type Coordinates = <Element<2, G, N, O> as LumpedItem<VolumetricHeatCapacity>>::Coordinates;
    type Properties = <Element<2, G, N, O> as LumpedItem<VolumetricHeatCapacity>>::Properties;
    type Lumped = <Element<2, G, N, O> as LumpedItem<VolumetricHeatCapacity>>::Lumped;
    fn nodal_lumped(
        &self,
        capacities: &Self::Properties,
        coordinates: &Self::Coordinates,
    ) -> Self::Lumped {
        Element::nodal_lumped(&self.element, capacities, coordinates)
    }
}

impl<const G: usize, const M: usize, const N: usize, const O: usize, const P: usize>
    HeatCapacityFiniteElement<G, M, N, P> for Planar<G, N, O>
where
    Self: FiniteElement<G, M, N, P> + ConsistentMass,
    Element<2, G, N, O>: HeatCapacityFiniteElement<G, M, N, P>,
{
    fn nodal_heat_capacities(
        &self,
        capacities: &IntegrationHeatCapacities<G>,
    ) -> ElementNodalHeatCapacities<P> {
        Element::nodal_heat_capacities(&self.element, capacities)
    }
}

impl<const G: usize, const N: usize, const O: usize> VolumeItem<2> for Planar<G, N, O>
where
    Element<2, G, N, O>: VolumeItem<2>,
{
    type Coordinates = <Element<2, G, N, O> as VolumeItem<2>>::Coordinates;
    fn for_each_sample(
        &self,
        reference_coordinates: &Self::Coordinates,
        sample: &mut impl FnMut(usize, &ReferenceCoordinate<2>, Quantity<Volume>),
    ) {
        Element::for_each_sample(&self.element, reference_coordinates, sample)
    }
}

impl<L, const G: usize, const M: usize, const N: usize, const O: usize, const P: usize>
    DiffusiveFiniteElement<L, G, M, N, P, 2> for Planar<G, N, O>
where
    L: Diffusive,
    Element<2, G, N, O>: DiffusiveFiniteElement<L, G, M, N, P, 2>,
    Self: FiniteElement<G, M, N, P>,
{
    fn gradients(&self, nodal_fields: &ElementNodalFields<L, N>) -> ElementGradients<L, G, 2> {
        Element::gradients(&self.element, nodal_fields)
    }
}

impl<C, const G: usize, const N: usize, const O: usize> DiffusionItem<C, 2> for Planar<G, N, O>
where
    C: Diffusion<2>,
    Element<2, G, N, O>: DiffusionItem<C, 2>,
{
    type Fields = <Element<2, G, N, O> as DiffusionItem<C, 2>>::Fields;
    type Forces = <Element<2, G, N, O> as DiffusionItem<C, 2>>::Forces;
    type Stiffnesses = <Element<2, G, N, O> as DiffusionItem<C, 2>>::Stiffnesses;
    type Error = <Element<2, G, N, O> as DiffusionItem<C, 2>>::Error;
    fn potential(
        &self,
        constitutive_model: &C,
        nodal_fields: &Self::Fields,
    ) -> Result<Quantity<<C::Balance as Diffusive>::Energy>, Self::Error> {
        Element::potential(&self.element, constitutive_model, nodal_fields)
    }
    fn nodal_forces(
        &self,
        constitutive_model: &C,
        nodal_fields: &Self::Fields,
    ) -> Result<Self::Forces, Self::Error> {
        DiffusionItem::nodal_forces(&self.element, constitutive_model, nodal_fields)
    }
    fn nodal_stiffnesses(
        &self,
        constitutive_model: &C,
        nodal_fields: &Self::Fields,
    ) -> Result<Self::Stiffnesses, Self::Error> {
        DiffusionItem::nodal_stiffnesses(&self.element, constitutive_model, nodal_fields)
    }
}

impl<const G: usize, const N: usize, const O: usize> SolidItem for Planar<G, N, O> {
    type Coordinates = PlanarElementNodalCoordinates<N>;
    type Velocities = PlanarElementNodalVelocities<N>;
    type DeformationGradients = DeformationGradientList<G>;
    type DeformationGradientRates = DeformationGradientRateList<G>;
    fn deformation_gradients(
        &self,
        nodal_coordinates: &PlanarElementNodalCoordinates<N>,
    ) -> DeformationGradientList<G> {
        Element::deformation_gradients(&self.element, nodal_coordinates)
    }
    fn deformation_gradient_rates(
        &self,
        nodal_coordinates: &PlanarElementNodalCoordinates<N>,
        nodal_velocities: &PlanarElementNodalVelocities<N>,
    ) -> DeformationGradientRateList<G> {
        Element::deformation_gradient_rates(&self.element, nodal_coordinates, nodal_velocities)
    }
}

impl<C, const G: usize, const N: usize, const O: usize> ElasticItem<PlaneStrain<C>>
    for Planar<G, N, O>
where
    C: Elastic,
{
    type Forces = PlanarElementNodalForcesSolid<N>;
    type Stiffnesses = PlanarElementNodalStiffnessesSolid<N>;
    type Error = FiniteElementError;
    fn nodal_forces(
        &self,
        constitutive_model: &PlaneStrain<C>,
        nodal_coordinates: &PlanarElementNodalCoordinates<N>,
    ) -> Result<PlanarElementNodalForcesSolid<N>, FiniteElementError> {
        ElasticItem::nodal_forces(&self.element, constitutive_model, nodal_coordinates)
    }
    fn nodal_stiffnesses(
        &self,
        constitutive_model: &PlaneStrain<C>,
        nodal_coordinates: &PlanarElementNodalCoordinates<N>,
    ) -> Result<PlanarElementNodalStiffnessesSolid<N>, FiniteElementError> {
        ElasticItem::nodal_stiffnesses(&self.element, constitutive_model, nodal_coordinates)
    }
}

impl<C, const G: usize, const N: usize, const O: usize> ViscoelasticItem<PlaneStrain<C>>
    for Planar<G, N, O>
where
    C: Viscoelastic,
{
    type Forces = PlanarElementNodalForcesSolid<N>;
    type Stiffnesses = PlanarElementNodalStiffnessesSolid<N>;
    type Dampings = PlanarElementNodalDampingsSolid<N>;
    type Error = FiniteElementError;
    fn nodal_forces(
        &self,
        constitutive_model: &PlaneStrain<C>,
        nodal_coordinates: &PlanarElementNodalCoordinates<N>,
        nodal_velocities: &PlanarElementNodalVelocities<N>,
    ) -> Result<PlanarElementNodalForcesSolid<N>, FiniteElementError> {
        ViscoelasticItem::nodal_forces(
            &self.element,
            constitutive_model,
            nodal_coordinates,
            nodal_velocities,
        )
    }
    fn nodal_stiffnesses(
        &self,
        constitutive_model: &PlaneStrain<C>,
        nodal_coordinates: &PlanarElementNodalCoordinates<N>,
        nodal_velocities: &PlanarElementNodalVelocities<N>,
    ) -> Result<PlanarElementNodalStiffnessesSolid<N>, FiniteElementError> {
        ViscoelasticItem::nodal_stiffnesses(
            &self.element,
            constitutive_model,
            nodal_coordinates,
            nodal_velocities,
        )
    }
    fn nodal_dampings(
        &self,
        constitutive_model: &PlaneStrain<C>,
        nodal_coordinates: &PlanarElementNodalCoordinates<N>,
        nodal_velocities: &PlanarElementNodalVelocities<N>,
    ) -> Result<PlanarElementNodalDampingsSolid<N>, FiniteElementError> {
        ViscoelasticItem::nodal_dampings(
            &self.element,
            constitutive_model,
            nodal_coordinates,
            nodal_velocities,
        )
    }
}

impl<C, const G: usize, const N: usize, const O: usize> HyperelasticItem<PlaneStrain<C>>
    for Planar<G, N, O>
where
    C: Hyperelastic,
    Self: FiniteElement<G, M, N, N>,
    Element<2, G, N, O>: FiniteElement<G, M, N, N>,
{
    fn helmholtz_free_energy(
        &self,
        constitutive_model: &PlaneStrain<C>,
        nodal_coordinates: &PlanarElementNodalCoordinates<N>,
    ) -> Result<Quantity<Energy>, FiniteElementError> {
        HyperelasticItem::helmholtz_free_energy(
            &self.element,
            constitutive_model,
            nodal_coordinates,
        )
    }
}

impl<C, const G: usize, const N: usize, const O: usize> ElasticHyperviscousItem<PlaneStrain<C>>
    for Planar<G, N, O>
where
    C: ElasticHyperviscous,
    Self: FiniteElement<G, M, N, N>,
    Element<2, G, N, O>: FiniteElement<G, M, N, N>,
{
    fn viscous_dissipation(
        &self,
        constitutive_model: &PlaneStrain<C>,
        nodal_coordinates: &PlanarElementNodalCoordinates<N>,
        nodal_velocities: &PlanarElementNodalVelocities<N>,
    ) -> Result<Quantity<Power>, FiniteElementError> {
        Element::viscous_dissipation(
            &self.element,
            constitutive_model,
            nodal_coordinates,
            nodal_velocities,
        )
    }
    fn dissipation_potential(
        &self,
        constitutive_model: &PlaneStrain<C>,
        nodal_coordinates: &PlanarElementNodalCoordinates<N>,
        nodal_velocities: &PlanarElementNodalVelocities<N>,
    ) -> Result<Quantity<Power>, FiniteElementError> {
        Element::dissipation_potential(
            &self.element,
            constitutive_model,
            nodal_coordinates,
            nodal_velocities,
        )
    }
}

impl<C, const G: usize, const N: usize, const O: usize> HyperviscoelasticItem<PlaneStrain<C>>
    for Planar<G, N, O>
where
    C: Hyperviscoelastic,
    Self: FiniteElement<G, M, N, N>,
    Element<2, G, N, O>: FiniteElement<G, M, N, N>,
{
    fn helmholtz_free_energy(
        &self,
        constitutive_model: &PlaneStrain<C>,
        nodal_coordinates: &PlanarElementNodalCoordinates<N>,
    ) -> Result<Quantity<Energy>, FiniteElementError> {
        HyperviscoelasticItem::helmholtz_free_energy(
            &self.element,
            constitutive_model,
            nodal_coordinates,
        )
    }
}

impl<C, const G: usize, const N: usize, const O: usize>
    ThermoelasticThermalConductionFiniteElement<C, G, 2, N, N> for Planar<G, N, O>
where
    C: ThermoelasticThermalConduction<2>,
    Self: SolidThermalFiniteElement<G, 2, N, N>,
    Element<2, G, N, O>: ThermoelasticThermalConductionFiniteElement<C, G, 2, N, N>,
{
    fn nodal_forces(
        &self,
        constitutive_model: &C,
        nodal_coordinates: &TensorRank1List<2, Current, N, Length>,
        nodal_temperatures: &ElementNodalTemperatures<N>,
    ) -> Result<ElementNodalForcesSolidThermal<N, 2>, FiniteElementError> {
        ThermoelasticThermalConductionFiniteElement::nodal_forces(
            &self.element,
            constitutive_model,
            nodal_coordinates,
            nodal_temperatures,
        )
    }
    fn nodal_stiffnesses(
        &self,
        constitutive_model: &C,
        nodal_coordinates: &TensorRank1List<2, Current, N, Length>,
        nodal_temperatures: &ElementNodalTemperatures<N>,
    ) -> Result<ElementNodalStiffnessesSolidThermal<N, 2>, FiniteElementError> {
        ThermoelasticThermalConductionFiniteElement::nodal_stiffnesses(
            &self.element,
            constitutive_model,
            nodal_coordinates,
            nodal_temperatures,
        )
    }
}

impl<C, const G: usize, const N: usize, const O: usize>
    ThermoelasticThermalConductionRateFiniteElement<C, G, 2, N, N> for Planar<G, N, O>
where
    C: ThermoelasticThermalConduction<2>,
    Self: SolidThermalFiniteElement<G, 2, N, N>,
    Element<2, G, N, O>: ThermoelasticThermalConductionRateFiniteElement<C, G, 2, N, N>,
{
    fn nodal_forces(
        &self,
        constitutive_model: &C,
        nodal_coordinates: &TensorRank1List<2, Current, N, Length>,
        nodal_velocities: &TensorRank1List<2, Current, N, Velocity>,
        nodal_temperatures: &ElementNodalTemperatures<N>,
    ) -> Result<ElementNodalForcesSolidThermal<N, 2>, FiniteElementError> {
        ThermoelasticThermalConductionRateFiniteElement::nodal_forces(
            &self.element,
            constitutive_model,
            nodal_coordinates,
            nodal_velocities,
            nodal_temperatures,
        )
    }
    fn nodal_stiffnesses(
        &self,
        constitutive_model: &C,
        nodal_coordinates: &TensorRank1List<2, Current, N, Length>,
        nodal_velocities: &TensorRank1List<2, Current, N, Velocity>,
        nodal_temperatures: &ElementNodalTemperatures<N>,
    ) -> Result<
        (
            ElementNodalStiffnessesSolidThermal<N, 2>,
            ElementNodalHeatingStiffnessesSolidThermal<N, 2>,
            ElementNodalHeatingsSolidThermal<N, 2>,
        ),
        FiniteElementError,
    > {
        ThermoelasticThermalConductionRateFiniteElement::nodal_stiffnesses(
            &self.element,
            constitutive_model,
            nodal_coordinates,
            nodal_velocities,
            nodal_temperatures,
        )
    }
}
