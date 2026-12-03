use super::*;

fn boxes(count: usize) -> Vec<Bounds> {
    // Points along a bent line, so that each axis takes its turn as the widest.
    (0..count)
        .map(|index| {
            let at = index as f32;
            let low = [at * 3.0, (at * 0.37).sin() * 20.0, (index % 7) as f32];
            Bounds { min: low, max: [low[0] + 1.0, low[1] + 2.0, low[2] + 0.5] }
        })
        .collect()
}

#[test]
fn no_leaf_gives_no_node_and_one_leaf_a_root_of_one_child() {
    assert!(tree(&[]).nodes.is_empty());
    let one = tree(&boxes(1));
    assert_eq!(one.nodes, [vec![Child::Leaf(0)]]);
    assert_eq!(one.bounds, boxes(1));
}

#[test]
fn up_to_four_leaves_hang_from_the_root() {
    let four = tree(&boxes(4));
    assert_eq!(four.nodes.len(), 1);
    assert_eq!(four.nodes[0].len(), 4);
    let five = tree(&boxes(5));
    assert!(five.nodes.len() > 1 && five.nodes[0].len() == 4);
}

#[test]
fn every_leaf_is_under_the_root_once_and_every_box_holds_what_is_below() {
    for count in [1usize, 2, 3, 4, 5, 6, 7, 8, 9, 16, 17, 63, 64, 65, if cfg!(miri) { 66 } else { 1000 }] {
        let leaves = boxes(count);
        let built = tree(&leaves);
        let mut seen = vec![0u32; count];
        let mut reached = vec![0u32; built.nodes.len()];
        reached[0] = 1;
        for (index, children) in built.nodes.iter().enumerate() {
            assert!((1..=4).contains(&children.len()), "{count} leaves");
            let mut around = Bounds::NONE;
            for child in children {
                match *child {
                    Child::Leaf(leaf) => {
                        seen[leaf] += 1;
                        around.add(&leaves[leaf]);
                    }
                    Child::Node(below) => {
                        // A node comes before the nodes below it.
                        assert!(below > index);
                        reached[below] += 1;
                        around.add(&built.bounds[below]);
                    }
                }
            }
            assert_eq!(around, built.bounds[index]);
        }
        assert!(seen.iter().all(|times| *times == 1), "{count} leaves: {seen:?}");
        assert!(reached.iter().all(|times| *times == 1), "{count} leaves: {reached:?}");
        // Four children a node: a tree of n leaves is at most about log4 deep,
        // so it has far fewer nodes than leaves.
        assert!(built.nodes.len() <= count.max(1));
    }
}

#[test]
fn the_same_leaves_give_the_same_tree() {
    let leaves = boxes(300);
    assert_eq!(tree(&leaves).nodes, tree(&leaves).nodes);
}

#[test]
fn a_box_of_points_and_its_words() {
    let bounds = Bounds::of(&[[1.0, 5.0, -2.0], [3.0, 4.0, 0.0]]);
    assert_eq!(bounds, Bounds { min: [1.0, 4.0, -2.0], max: [3.0, 5.0, 0.0] });
    assert_eq!(bounds.words(), [1.0f32, 4.0, -2.0, 3.0, 5.0, 0.0].map(f32::to_bits));
    assert!(
        bounds.finite()
            && !Bounds::of(&[[f32::NAN, 0.0, 0.0]]).finite()
            && !Bounds::of(&[[f32::INFINITY, 0.0, 0.0]]).finite()
    );
}
