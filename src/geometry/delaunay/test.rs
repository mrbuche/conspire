use super::{Delaunay, Predicates, face};
use crate::geometry::Coordinates;
use crate::math::assert::AssertionError;
use core::{array::from_fn, cmp::Ordering};

pub(super) fn coordinates<const D: usize>(points: &[[f64; D]]) -> Coordinates<D> {
    points.iter().map(|&point| point.into()).collect()
}

pub(super) fn slots<const D: usize>(delaunay: &Delaunay<D>)
where
    Delaunay<D>: Predicates<D>,
{
    assert_eq!(delaunay.generation.len(), delaunay.len());
    let mut free = delaunay.free.clone();
    free.sort_unstable();
    free.dedup();
    assert_eq!(free.len(), delaunay.free.len());
    let dead: Vec<usize> = (0..delaunay.len())
        .filter(|&slot| !delaunay.alive(slot))
        .collect();
    assert_eq!(free, dead);
    (0..delaunay.len())
        .filter(|&slot| delaunay.alive(slot))
        .for_each(|slot| {
            delaunay.neighbors(slot).iter().for_each(|&neighbor| {
                assert!(delaunay.alive(neighbor), "{slot} has a freed neighbor");
                assert!(delaunay.neighbors(neighbor).contains(&slot));
            })
        });
}

pub(super) fn check<const D: usize>(delaunay: &Delaunay<D>) -> Result<(), AssertionError>
where
    Delaunay<D>: Predicates<D>,
{
    slots(delaunay);
    for index in (0..delaunay.len()).filter(|&index| delaunay.alive(index)) {
        let nodes = delaunay.nodes(index);
        for slot in 0..=D {
            let neighbor = delaunay.neighbors(index)[slot];
            let back = delaunay
                .neighbors(neighbor)
                .iter()
                .position(|&other| other == index)
                .ok_or("a neighbor does not point back")?;
            assert_eq!(face(nodes, slot), face(delaunay.nodes(neighbor), back));
        }

        if let Some(slot) = delaunay.infinite(index) {
            let inner = delaunay.neighbors(index)[slot];
            assert!(delaunay.infinite(inner).is_none());
            let &opposite = delaunay
                .nodes(inner)
                .iter()
                .find(|node| !nodes.contains(node))
                .ok_or("a neighbor has no node of its own")?;
            assert_eq!(
                delaunay.orientation(index, slot, opposite, &delaunay.points[opposite]),
                Ordering::Less
            );
        } else {
            assert_eq!(
                delaunay.orient_nodes(|slot| (nodes[slot], &delaunay.points[nodes[slot]])),
                Ordering::Greater
            );
        }
    }
    Ok(())
}

pub(super) const CELLS: i64 = 4;

pub(super) fn lattice<const D: usize>() -> (Vec<[i64; D]>, Vec<usize>) {
    let side = CELLS + 1;
    let node = |point: [i64; D]| point.iter().fold(0, |node, &x| node * side + x) as usize;
    let digits = |mut number: i64, base: i64| {
        let mut point = [0; D];
        point.iter_mut().rev().for_each(|x| {
            *x = number % base;
            number /= base
        });
        point
    };
    let points = (0..side.pow(D as u32))
        .map(|number| digits(number, side))
        .collect();
    let paths: Vec<[i64; D]> = (0..(D as i64).pow(D as u32))
        .map(|number| digits(number, D as i64))
        .filter(|path| (0..D as i64).all(|axis| path.contains(&axis)))
        .collect();
    let mut nodes = Vec::new();
    (0..CELLS.pow(D as u32)).for_each(|cell| {
        paths.iter().for_each(|path| {
            let mut corner = digits(cell, CELLS);
            nodes.push(node(corner));
            path.iter().for_each(|&axis| {
                corner[axis as usize] += 1;
                nodes.push(node(corner));
            })
        })
    });
    (points, nodes)
}

pub(super) fn determinant<const D: usize>(points: &[[i64; D]]) -> i64 {
    let last = points[D];
    let edges: Vec<[i64; D]> = (0..D)
        .map(|i| from_fn(|axis| points[i][axis] - last[axis]))
        .collect();
    match D {
        2 => edges[0][0] * edges[1][1] - edges[0][1] * edges[1][0],
        3 => {
            let [u, v, w] = [0, 1, 2].map(|i| edges[i]);
            u[0] * (v[1] * w[2] - v[2] * w[1])
                + u[1] * (v[2] * w[0] - v[0] * w[2])
                + u[2] * (v[0] * w[1] - v[1] * w[0])
        }
        _ => unreachable!(),
    }
}

pub(super) fn floats<const D: usize>(points: &[[i64; D]]) -> Vec<[f64; D]> {
    points.iter().map(|point| point.map(|x| x as f64)).collect()
}
