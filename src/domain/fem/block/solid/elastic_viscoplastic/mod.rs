use crate::domain::AtItems;
use crate::{
    constitutive::{
        fluid::viscoplastic::ViscoplasticStateVariables as PointStateVariables,
        solid::elastic_viscoplastic::ElasticViscoplastic,
    },
    fem::{
        ElementModelError, NodalCoordinates,
        block::Block,
        element::solid::{
            SolidFiniteElement, elastic_viscoplastic::ElasticViscoplasticFiniteElement,
        },
        solid::elastic_viscoplastic::ElasticViscoplasticDaeElements,
    },
    math::{
        Derivative, Differentiable, Quantity, Tensor, TensorVec, TensorVector,
        integrate::{EvolvedIncrement, Integrable, List, StateEvolution},
    },
    mechanics::DeformationGradient,
    units::Time,
};
use core::any::type_name;

pub use crate::domain::block::solid::viscoplastic::{
    ViscoplasticEvolution, ViscoplasticStateVariables, ViscoplasticStateVariablesHistory,
};

fn flatten_state<const G: usize, Y>(
    state: &ViscoplasticStateVariables<G, Y>,
) -> TensorVector<PointStateVariables<Y>>
where
    Y: Clone + Tensor,
{
    state
        .iter()
        .flat_map(|element_state| element_state.iter().cloned())
        .collect()
}

fn unflatten_state<const G: usize, Y>(
    flat: &TensorVector<PointStateVariables<Y>>,
) -> ViscoplasticStateVariables<G, Y>
where
    Y: Clone + Tensor,
{
    flat.as_slice()
        .chunks(G)
        .map(|chunk| chunk.iter().cloned().collect())
        .collect()
}

impl<C, F, const G: usize, const N: usize, const P: usize, Y, R, H>
    ElasticViscoplasticDaeElements<Y, 3> for Block<C, F, G, 3, N, P, R, H>
where
    F: SolidFiniteElement<G, 3, N, P> + ElasticViscoplasticFiniteElement<C, G, 3, N, P, Y>,
    Y: Clone + Differentiable<Time> + Tensor,
    C: ElasticViscoplastic<Y>
        + StateEvolution<
            Time,
            Y,
            Drive = DeformationGradient,
            Field: Integrable<Point = PointStateVariables<Y>>,
        >,
    EvolvedIncrement<C, Time, Y>: Clone + Differentiable<Time>,
    TensorVector<PointStateVariables<Y>>:
        Tensor<Item = PointStateVariables<Y>, Unit = <PointStateVariables<Y> as Tensor>::Unit>,
    TensorVector<EvolvedIncrement<C, Time, Y>>: Tensor<
            Item = EvolvedIncrement<C, Time, Y>,
            Unit = <EvolvedIncrement<C, Time, Y> as Tensor>::Unit,
        >,
    ViscoplasticStateVariables<G, Y>: Clone + Differentiable + Tensor,
    ViscoplasticStateVariablesHistory<G, Y>: TensorVec<Item = ViscoplasticStateVariables<G, Y>>,
{
    type Field = List<<C as StateEvolution<Time, Y>>::Field>;
    type State = ViscoplasticStateVariables<G, Y>;
    type History = ViscoplasticStateVariablesHistory<G, Y>;
    fn flatten(state: &ViscoplasticStateVariables<G, Y>) -> TensorVector<PointStateVariables<Y>> {
        flatten_state::<G, Y>(state)
    }
    fn unflatten(flat: &TensorVector<PointStateVariables<Y>>) -> ViscoplasticStateVariables<G, Y> {
        unflatten_state::<G, Y>(flat)
    }
    fn dae_rate(
        &self,
        t: Quantity<Time>,
        nodal_coordinates: &NodalCoordinates<3>,
        flat: &TensorVector<PointStateVariables<Y>>,
    ) -> Result<TensorVector<Derivative<EvolvedIncrement<C, Time, Y>, Time>>, ElementModelError>
    {
        let model = self.constitutive_model();
        self.elements()
            .iter()
            .zip(self.connectivity())
            .enumerate()
            .flat_map(|(e, (element, nodes))| {
                let element_coordinates = Self::element_coordinates(nodal_coordinates, nodes);
                element
                    .deformation_gradients(&element_coordinates)
                    .iter()
                    .enumerate()
                    .map(|(g, deformation_gradient)| {
                        model.state_rate(t, deformation_gradient, &flat[e * G + g])
                    })
                    .collect::<Vec<_>>()
            })
            .collect_at_items()
            .map_err(|error| ElementModelError::new(type_name::<Self>(), error))
    }
}
