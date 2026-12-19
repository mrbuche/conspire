pub mod thermoelastic_thermal_conduction;

use crate::{
    domain::item::solid::SolidItem,
    fem::element::{
        FiniteElement,
        thermal::{ThermalFiniteElement, conduction::ElementNodalStiffnessesThermal},
    },
    math::{
        Current, Quantity, TensorRank1, TensorRank1List, TensorRank1List2D, TensorRank2List2D,
        TensorTupleList,
    },
    mechanics::{DeformationGradientList, DeformationGradientRateList},
    units::{Force, ForcePerLength, ForcePerTemperature, Length, Power, PowerPerLength, Velocity},
};

pub type ElementNodalForcesSolidThermal<const N: usize, const D: usize = 3> =
    TensorTupleList<TensorRank1<D, Current, Force>, Quantity<Power>, N>;
pub type ElementNodalCouplingsSolidThermal<const N: usize, const D: usize = 3> =
    TensorRank1List2D<D, Current, N, N, ForcePerTemperature>;
pub type ElementNodalHeatingsSolidThermal<const N: usize, const D: usize = 3> =
    TensorRank1List2D<D, Current, N, N, Force>;
pub type ElementNodalHeatingStiffnessesSolidThermal<const N: usize, const D: usize = 3> =
    TensorRank1List2D<D, Current, N, N, PowerPerLength>;
pub type ElementNodalStiffnessesSolidThermal<const N: usize, const D: usize = 3> = (
    TensorRank2List2D<D, Current, Current, N, N, ForcePerLength>,
    ElementNodalCouplingsSolidThermal<N, D>,
    ElementNodalStiffnessesThermal<N>,
);

pub trait SolidThermalFiniteElement<const G: usize, const M: usize, const N: usize, const P: usize>
where
    Self: FiniteElement<G, M, N, P>
        + SolidItem<
            Coordinates = TensorRank1List<M, Current, N, Length>,
            Velocities = TensorRank1List<M, Current, N, Velocity>,
            DeformationGradients = DeformationGradientList<G>,
            DeformationGradientRates = DeformationGradientRateList<G>,
        > + ThermalFiniteElement<G, M, N, P, M>,
{
}

impl<T, const G: usize, const M: usize, const N: usize, const P: usize>
    SolidThermalFiniteElement<G, M, N, P> for T
where
    T: FiniteElement<G, M, N, P>
        + SolidItem<
            Coordinates = TensorRank1List<M, Current, N, Length>,
            Velocities = TensorRank1List<M, Current, N, Velocity>,
            DeformationGradients = DeformationGradientList<G>,
            DeformationGradientRates = DeformationGradientRateList<G>,
        > + ThermalFiniteElement<G, M, N, P, M>,
{
}
