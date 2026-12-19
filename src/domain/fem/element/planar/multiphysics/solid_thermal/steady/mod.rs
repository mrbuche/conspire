use crate::{
    constitutive::multiphysics::ThermoelasticThermalConduction,
    fem::element::{
        Element, FiniteElementError,
        multiphysics::solid_thermal::{
            ElementNodalForcesSolidThermal, ElementNodalStiffnessesSolidThermal,
            SolidThermalFiniteElement,
            thermoelastic_thermal_conduction::steady::ThermoelasticThermalConductionFiniteElement,
        },
        planar::Planar,
        thermal::ElementNodalTemperatures,
    },
    math::{Current, TensorRank1List},
    units::Length,
};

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
        self.element
            .nodal_forces(constitutive_model, nodal_coordinates, nodal_temperatures)
    }
    fn nodal_stiffnesses(
        &self,
        constitutive_model: &C,
        nodal_coordinates: &TensorRank1List<2, Current, N, Length>,
        nodal_temperatures: &ElementNodalTemperatures<N>,
    ) -> Result<ElementNodalStiffnessesSolidThermal<N, 2>, FiniteElementError> {
        self.element
            .nodal_stiffnesses(constitutive_model, nodal_coordinates, nodal_temperatures)
    }
}
