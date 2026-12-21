use crate::{
    domain::item::solid::contraction::{
        Contracted, ContractedWithRates, DampingsFromRateTangents, ForcesFromStresses,
        StiffnessesFromTangents,
    },
    mechanics::{
        Dampings, FirstPiolaKirchhoffRateTangentStiffnesses, FirstPiolaKirchhoffStresses,
        FirstPiolaKirchhoffTangentStiffnesses, Forces, Stiffnesses,
    },
    vem::element::{
        Element, ElementNodalCoordinates, VirtualElement, VirtualElementError,
        solid::{dampings, forces, stiffnesses},
    },
};

impl Contracted for Element
where
    Self: VirtualElement,
{
    type Forces = Forces;
    type Stiffnesses = Stiffnesses;
    type Stresses = FirstPiolaKirchhoffStresses;
    type Tangents = FirstPiolaKirchhoffTangentStiffnesses;
    type Error = VirtualElementError;
}

impl ForcesFromStresses for Element
where
    Self: VirtualElement,
{
    fn contract_forces(
        &self,
        stresses: &FirstPiolaKirchhoffStresses,
        _: &ElementNodalCoordinates,
    ) -> Forces {
        forces(
            stresses,
            self.gradient_vectors(),
            self.integration_weights(),
        )
    }
}

impl StiffnessesFromTangents for Element
where
    Self: VirtualElement,
{
    fn contract_stiffnesses(
        &self,
        tangents: &FirstPiolaKirchhoffTangentStiffnesses,
        _: &ElementNodalCoordinates,
    ) -> Stiffnesses {
        stiffnesses(
            tangents,
            self.gradient_vectors(),
            self.integration_weights(),
        )
    }
}

impl ContractedWithRates for Element
where
    Self: VirtualElement,
{
    type RateTangents = FirstPiolaKirchhoffRateTangentStiffnesses;
}

impl DampingsFromRateTangents for Element
where
    Self: VirtualElement,
{
    type Dampings = Dampings;
    fn contract_dampings(
        &self,
        rate_tangents: &FirstPiolaKirchhoffRateTangentStiffnesses,
        _: &ElementNodalCoordinates,
    ) -> Dampings {
        dampings(
            rate_tangents,
            self.gradient_vectors(),
            self.integration_weights(),
        )
    }
}
