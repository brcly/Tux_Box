use super::*;

/// A node buffer built by hand. A bottom-level structure of it is one box over
/// up to four triangle leaves, so these tests need no bottom-level builder.
struct Heap {
    words: Vec<u32>,
}

type Triangle = [[f32; 3]; 3];

impl Heap {
    fn new() -> Self {
        Self { words: vec![0; 64] }
    }

    fn append(&mut self, words: &[u32]) -> u64 {
        self.words.resize(self.words.len().next_multiple_of(64), 0);
        let offset = 4 * self.words.len();
        self.words.extend_from_slice(words);
        offset as u64
    }

    /// Up to four triangles, each a leaf under one box.
    fn structure(&mut self, triangles: &[Triangle]) -> Structure {
        self.framed(triangles, 0x007f_7f7f, [1.0; 3], [0.0; 3])
    }

    /// The same, with its leaves and boxes in the frame `(v - moved) * scale`
    /// that the compression word and the bounds say.
    fn framed(&mut self, triangles: &[Triangle], compression: u32, scale: [f32; 3], moved: [f32; 3]) -> Structure {
        let all = triangles.iter().fold(Bounds::EMPTY, |b, t| b.join(around(t)));
        let triangles: Vec<Triangle> =
            triangles.iter().map(|t| t.map(|v| core::array::from_fn(|i| (v[i] - moved[i]) * scale[i]))).collect();
        let triangles = &triangles[..];
        assert!((1..=4).contains(&triangles.len()));
        let (leaves, root) = (2, 2 + triangles.len());
        let mut words = vec![0u32; 16 * (root + 2)];
        words[header::ROOT] = (root as u32) << 3 | BOX32;
        words[header::NODES] = 64 * leaves as u32;
        words[header::PARENTS] = 64;
        words[header::COMPRESSION] = compression;
        words[16..32].fill(NONE);
        for slot in 0..4 {
            words[16 * root + slot] = NONE;
        }
        for (i, t) in triangles.iter().enumerate() {
            for (k, v) in t.iter().flatten().enumerate() {
                words[16 * (leaves + i) + k] = v.to_bits();
            }
            words[16 * (leaves + i) + 13] = i as u32;
            words[16 * root + i] = ((leaves + i) as u32) << 3;
            let b = around(t);
            for axis in 0..3 {
                words[16 * root + 4 + 6 * i + axis] = b.min[axis].to_bits();
                words[16 * root + 7 + 6 * i + axis] = b.max[axis].to_bits();
            }
        }
        let root = words[header::ROOT];
        let offset = self.append(&words);
        Structure { offset, root, compression, bounds: all }
    }

    fn word(&self, at: u64) -> u32 {
        self.words[(at / 4) as usize]
    }

    fn float(&self, at: u64) -> f32 {
        f32::from_bits(self.word(at))
    }
}

fn around(t: &Triangle) -> Bounds {
    t.iter().fold(Bounds::EMPTY, |b, &v| b.join(Bounds { min: v, max: v }))
}

#[derive(Clone, Copy, Debug, PartialEq)]
struct Hit {
    t: f32,
    instance: u32,
    primitive: u32,
}

#[derive(Clone, Copy)]
struct Ray {
    origin: [f32; 3],
    direction: [f32; 3],
    limit: f32,
}

fn dot(a: [f32; 3], b: [f32; 3]) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn triangle(ray: &Ray, t: &Triangle) -> Option<f32> {
    let sub = |a: [f32; 3], b: [f32; 3]| -> [f32; 3] { core::array::from_fn(|i| a[i] - b[i]) };
    let cross =
        |a: [f32; 3], b: [f32; 3]| [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
    let (e1, e2, from) = (sub(t[1], t[0]), sub(t[2], t[0]), sub(ray.origin, t[0]));
    let (p, q) = (cross(ray.direction, e2), cross(from, e1));
    let det = dot(e1, p);
    let (u, v, dist) = (dot(from, p) / det, dot(ray.direction, q) / det, dot(e2, q) / det);
    (u >= 0.0 && v >= 0.0 && u + v <= 1.0 && dist >= 0.0 && dist < ray.limit).then_some(dist)
}

/// One box node's children that the ray enters, nearest first, in the order a
/// walk takes them: leaves before boxes and instances.
fn children(heap: &Heap, at: u64, ray: &Ray) -> Vec<u32> {
    let mut found = Vec::new();
    for child in 0..4u64 {
        let pointer = heap.word(at + 4 * child);
        if pointer == NONE {
            continue;
        }
        let (mut near, mut far) = (0.0f32, ray.limit);
        for axis in 0..3 {
            let bound = |k: u64| {
                (heap.float(at + 16 + 24 * child + 12 * k + 4 * axis) - ray.origin[axis as usize])
                    / ray.direction[axis as usize]
            };
            near = near.max(bound(0).min(bound(1)));
            far = far.min(bound(0).max(bound(1)));
        }
        if near <= far {
            found.push((pointer >> 2 & 1, near, pointer));
        }
    }
    found.sort_by(|a, b| a.0.cmp(&b.0).then(a.1.total_cmp(&b.1)));
    found.into_iter().map(|c| c.2).collect()
}

/// A walk as the title's programs make it: one ray at a time through scene and
/// structures with a stack of `stack` entries that drops its oldest when full,
/// and the climb through the parents once it is empty. A box's own leaves have
/// to fit the stack, as they do the title's. Also counts the climbs.
fn walk(heap: &Heap, scene: u64, mut ray: Ray, mask: u32, stack: usize) -> (Option<Hit>, usize) {
    let header = |base: u64, word: usize| heap.word(base + 4 * word as u64);
    let world = ray;
    let (mut best, mut climbs) = (None, 0);
    let (mut base, mut instance, mut kept, mut dropped) = (scene, 0u32, std::collections::VecDeque::new(), false);
    let mut next = header(scene, header::ROOT);
    // The last box or instance entered, and whether this visit climbed to it.
    let (mut last, mut climbed) = (next, false);
    if next == 0 {
        return (None, 0);
    }
    for _ in 0..1_000_000 {
        let at = base + u64::from(next >> 3) * 64;
        let mut entered: Vec<u32> = Vec::new();
        match next & 7 {
            BOX32 => {
                entered = children(heap, at, &ray);
                if climbed {
                    // Go on after the child the climb came from.
                    let from = entered.iter().position(|&c| c == last);
                    entered = from.map_or(Vec::new(), |i| entered[i + 1..].to_vec());
                }
                last = next;
            }
            INSTANCE => {
                let word = |i: usize| heap.word(at + 4 * i as u64);
                if word(record::ID_MASK) >> 24 & mask != 0 {
                    let f = |i: usize| f32::from_bits(word(record::TO_OBJECT + i));
                    let rotate = |v: [f32; 3]| -> [f32; 3] {
                        if word(record::ROOT) >> 31 != 0 {
                            return v;
                        }
                        core::array::from_fn(|r| dot([f(3 + 3 * r), f(4 + 3 * r), f(5 + 3 * r)], v))
                    };
                    let o = rotate(world.origin);
                    ray.origin = core::array::from_fn(|i| o[i] + f(i));
                    ray.direction = rotate(world.direction);
                    (instance, base) = (next, u64::from(word(record::PAGE)) << 8);
                    entered = vec![word(record::ROOT) & 0x3fff_ffff];
                }
                last = next;
            }
            0 => {
                let t: Triangle =
                    core::array::from_fn(|v| core::array::from_fn(|i| heap.float(at + 12 * v as u64 + 4 * i as u64)));
                if let Some(t) = triangle(&ray, &t) {
                    (ray.limit, best) = (t, Some(Hit { t, instance, primitive: heap.word(at + 52) }));
                }
            }
            other => panic!("node type {other}"),
        }
        climbed = false;
        // The first child is next; the others wait, nearest on top, with the
        // structure they belong to.
        if let Some((&first, rest)) = entered.split_first() {
            for &c in rest.iter().rev() {
                kept.push_back((c, base, instance));
            }
            while kept.len() > stack {
                kept.pop_front();
                dropped = true;
            }
            next = first;
            continue;
        }
        if let Some((pointer, from, inside)) = kept.pop_back() {
            if from != base {
                // Back in the scene.
                (ray.origin, ray.direction, base) = (world.origin, world.direction, from);
            }
            (next, instance) = (pointer, inside);
            // The box this one hangs from is where a climb would start.
            last = owner(heap, base, next);
            continue;
        }
        if !dropped {
            return (best, climbs);
        }
        // Climb. A leaf's `last` is the box that holds it.
        let parent = |base: u64, node: u32| {
            let first = header(base, header::NODES) >> 6;
            heap.word(base + u64::from(header(base, header::PARENTS)) + 4 * u64::from((node >> 3) - first))
        };
        let record = |node: u32| heap.word(scene + u64::from(node >> 3) * 64 + 4 * record::PARENT as u64);
        let mut up = if last & 7 == INSTANCE { record(last) } else { parent(base, last) };
        if up as i32 <= 0 && base != scene {
            (ray.origin, ray.direction, base) = (world.origin, world.direction, scene);
            last = instance;
            up = record(last);
        }
        if up as i32 <= 0 {
            return (best, climbs);
        }
        (next, climbed) = (up, true);
        climbs += 1;
    }
    panic!("the walk does not end");
}

/// Boxes and instances are their own place to climb from, leaves their box's.
fn owner(heap: &Heap, base: u64, pointer: u32) -> u32 {
    if pointer & 4 != 0 {
        return pointer;
    }
    heap.word(base + 4 * header::ROOT as u64)
}

struct Random(u32);

impl Random {
    fn next(&mut self, range: f32) -> f32 {
        self.0 = self.0.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        ((self.0 >> 8) as f32 / 8_388_608.0 - 1.0) * range
    }
    fn vector(&mut self, range: f32) -> [f32; 3] {
        [self.next(range), self.next(range), self.next(range)]
    }
}

const UNIT: [[f32; 4]; 3] = [[1., 0., 0., 0.], [0., 1., 0., 0.], [0., 0., 1., 0.]];

fn at(x: f32, y: f32, z: f32) -> [[f32; 4]; 3] {
    [[1., 0., 0., x], [0., 1., 0., y], [0., 0., 1., z]]
}

fn instance(to_world: [[f32; 4]; 3], id: u32, structure: u64) -> Instance {
    Instance { to_world, id_and_mask: 0xff00_0000 | id, contribution_and_flags: 0x0100_0000, structure }
}

const ADDRESS: u64 = 0x1_7422_2000;

fn one(heap: &mut Heap) -> Structure {
    heap.structure(&[[[-1., -1., 0.], [1., -1., 0.], [0., 1., 0.]]])
}

#[test]
fn record_holds_what_a_walk_reads() {
    let mut heap = Heap::new();
    let s = one(&mut heap);
    let turned = [[0., -2., 0., 5.], [2., 0., 0., -3.], [0., 0., 4., 1.]];
    let scene = write_scene(
        &[Instance {
            to_world: turned,
            id_and_mask: 0x4012_3456,
            contribution_and_flags: 0x0300_0007,
            structure: ADDRESS,
        }],
        |a| (a == ADDRESS).then_some(s),
    );
    assert_eq!((scene.active, scene.inactive, scene.missing, scene.refused), (1, 0, 0, 0));
    let w = &scene.words;
    // Header, one block of parents, one box, one record.
    assert_eq!(4 * w.len(), 64 + 64 + 128 + 128);
    assert_eq!((w[header::ROOT], w[header::NODES], w[header::PARENTS]), (2 << 3 | 5, 128, 64));
    assert_eq!(w[16], NONE, "the root has no parent");
    assert_eq!(w[32..36], [4 << 3 | 6, NONE, NONE, NONE]);
    let r = &w[64..96];
    assert_eq!(r[..4].iter().map(|&x| f32::from_bits(x)).collect::<Vec<_>>(), turned[0]);
    assert_eq!(r[12..16], [0x4012_3456, 0x0300_0007, s.root, (s.offset >> 8) as u32]);
    let inverse: Vec<f32> = r[16..28].iter().map(|&x| f32::from_bits(x)).collect();
    // x' = (y + 3) / 2, y' = (5 - x) / 2, z' = (z - 1) / 4.
    assert_eq!(inverse, [1.5, 2.5, -0.25, 0., 0.5, 0., -0.5, 0., 0., 0., 0., 0.25]);
    assert_eq!(r[28..32], [0, 2 << 3 | 5, 0x007f_7f7f, 0]);
}

#[test]
fn identity_rotation_is_marked_and_keeps_its_translation() {
    let mut heap = Heap::new();
    let s = one(&mut heap);
    let scene = write_scene(&[instance(at(1., 2., 3.), 0, ADDRESS)], |_| Some(s));
    assert_eq!(scene.words[64 + record::ROOT], s.root | 1 << 31);
    assert_eq!(scene.words[64 + record::TO_OBJECT..][..3], [-1f32, -2., -3.].map(f32::to_bits));
}

#[test]
fn scenes_without_active_instances_have_no_root() {
    for scene in [write_scene(&[], |_| None), write_scene(&[instance(UNIT, 1, ADDRESS)], |_| None)] {
        assert_eq!(scene.words[header::ROOT], 0);
        assert_eq!(scene.active, 0);
        assert_eq!(scene.words.len(), 16);
    }
}

#[test]
fn instances_are_left_out_by_cause() {
    let mut heap = Heap::new();
    let s = one(&mut heap);
    let masked = Instance { id_and_mask: 0x00ff_ffff, ..instance(UNIT, 0, ADDRESS) };
    let mut nan = UNIT;
    nan[0][0] = f32::NAN;
    let mut infinite = UNIT;
    infinite[1][3] = f32::INFINITY;
    let mut flat = UNIT;
    flat[2][2] = 0.0;
    let list = [
        masked,
        instance(UNIT, 1, 0),
        instance(nan, 2, ADDRESS),
        instance(UNIT, 3, ADDRESS + 256),
        instance(infinite, 4, ADDRESS),
        instance(flat, 5, ADDRESS),
        instance(UNIT, 6, ADDRESS),
    ];
    let scene = write_scene(&list, |a| (a == ADDRESS).then_some(s));
    assert_eq!((scene.active, scene.inactive, scene.missing, scene.refused), (1, 3, 1, 2));
    // The survivor keeps its place in the title's array.
    assert_eq!(scene.words[64 + record::INDEX], 6);
}

#[test]
fn structures_a_record_cannot_name_are_refused() {
    let mut heap = Heap::new();
    let good = one(&mut heap);
    let mut empty = good;
    empty.bounds = Bounds::EMPTY;
    for bad in [
        Structure { offset: 0, ..good },
        Structure { offset: good.offset + 64, ..good },
        Structure { offset: 1 << 32, ..good },
        Structure { root: 0, ..good },
        Structure { root: 1 << 29 | 5, ..good },
        Structure { root: 2 << 3 | 7, ..good },
        // Turned leaves, and scales that are no finite power of two.
        Structure { compression: 0x017f_7f7f, ..good },
        Structure { compression: 0x807f_007f, ..good },
        Structure { compression: 0x80ff_7f7f, ..good },
        empty,
    ] {
        let scene = write_scene(&[instance(UNIT, 0, ADDRESS)], |_| Some(bad));
        assert_eq!((scene.active, scene.refused), (0, 1), "{bad:?}");
    }
}

/// A structure away from the origin on x, scaled by 8, 1/4 and 2, moved on
/// the axis its bounds do not straddle.
fn scaled(heap: &mut Heap) -> (Structure, Triangle) {
    let t = [[5., -1., -2.], [9., -1., 1.], [5., 3., 1.]];
    (heap.framed(&[t], 0xc080_7d82, [8., 0.25, 2.], [7., 0., 0.]), t)
}

#[test]
fn rows_lead_into_the_frame_of_the_leaves() {
    let mut heap = Heap::new();
    let (s, _) = scaled(&mut heap);
    let scene = write_scene(&[instance(at(100., 200., 300.), 0, ADDRESS)], |_| Some(s));
    let r = &scene.words[64..96];
    let rows: Vec<f32> = r[16..28].iter().map(|&x| f32::from_bits(x)).collect();
    // 8 (x - 107), (y - 200) / 4, 2 (z - 300).
    assert_eq!(rows, [-856., -50., -600., 8., 0., 0., 0., 0.25, 0., 0., 0., 2.]);
    // Walks apply the rows only without the identity mark.
    assert_eq!(r[record::ROOT] >> 31, 0);
    assert_eq!(r[record::COMPRESSION], 0xc080_7d82);
    // Object to world and the boxes stay in the spaces they were.
    assert_eq!(f32::from_bits(r[3]), 100.);
    assert!(f32::from_bits(scene.words[36]) <= 105. && f32::from_bits(scene.words[39]) >= 109.);
    assert!(f32::from_bits(scene.words[39]) < 110.);
}

#[test]
fn a_scale_the_word_does_not_enable_is_not_applied() {
    let mut heap = Heap::new();
    let mut s = one(&mut heap);
    s.compression = 0x0080_7d82;
    let scene = write_scene(&[instance(UNIT, 0, ADDRESS)], |_| Some(s));
    assert_eq!(scene.words[64 + record::ROOT] >> 31, 1);
    assert_eq!(f32::from_bits(scene.words[64 + 19]), 1.);
}

#[test]
fn a_move_applies_to_axes_whose_bounds_miss_zero() {
    let mut heap = Heap::new();
    let mut s = one(&mut heap);
    s.compression = 0x407f_7f7f;
    s.bounds = Bounds { min: [-3., 2., -9.], max: [1., 6., -5.] };
    let scene = write_scene(&[instance(UNIT, 0, ADDRESS)], |_| Some(s));
    let rows: Vec<f32> = scene.words[64 + 16..64 + 19].iter().map(|&x| f32::from_bits(x)).collect();
    assert_eq!(rows, [0., -4., 7.]);
    // A translation alone keeps the identity mark: walks apply it regardless.
    assert_eq!(scene.words[64 + record::ROOT] >> 31, 1);
}

#[test]
fn the_root_word_says_what_the_stored_rows_are() {
    let mut heap = Heap::new();
    let (s, _) = scaled(&mut heap);
    let bits = |scene: Scene| scene.words[64 + record::ROOT] >> 30;
    // Scaled.
    assert_eq!(bits(write_scene(&[instance(at(1., 2., 3.), 0, ADDRESS)], |_| Some(s))), 0b01);
    // Scaled, and the instance undoes it: the stored rows are the identity.
    let undone = [[8., 0., 0., 4.], [0., 0.25, 0., 5.], [0., 0., 2., 6.]];
    assert_eq!(bits(write_scene(&[instance(undone, 0, ADDRESS)], |_| Some(s))), 0b11);
    // Neither, and the plain identity.
    let plain = one(&mut heap);
    let turned = [[0., -1., 0., 0.], [1., 0., 0., 0.], [0., 0., 1., 0.]];
    assert_eq!(bits(write_scene(&[instance(turned, 0, ADDRESS)], |_| Some(plain))), 0b00);
    assert_eq!(bits(write_scene(&[instance(UNIT, 0, ADDRESS)], |_| Some(plain))), 0b10);
    // The root itself stays in the bits a walk keeps.
    let root = write_scene(&[instance(undone, 0, ADDRESS)], |_| Some(s)).words[64 + record::ROOT];
    assert_eq!(root & 0x3fff_ffff, s.root);
}

#[test]
fn the_middle_of_the_bounds_is_rounded_as_the_leaves_were() {
    let mut heap = Heap::new();
    let mut s = one(&mut heap);
    s.compression = 0x407f_7f7f;
    // 8,388,609.5 exactly; 8,388,610 once the sum is a float.
    s.bounds = Bounds { min: [1., -1., -1.], max: [16_777_218., 1., 1.] };
    let scene = write_scene(&[instance(at(-8_388_610., 0., 0.), 0, ADDRESS)], |_| Some(s));
    assert_eq!(f32::from_bits(scene.words[64 + record::TO_OBJECT]), 0.0);
}

#[test]
fn a_walk_hits_a_turned_instance_of_a_scaled_structure_at_the_world_distance() {
    let mut heap = Heap::new();
    let (s, t) = scaled(&mut heap);
    let m = [[0., -2., 0., 5.], [2., 0., 0., -3.], [0., 0., -4., 1.]];
    let scene = write_scene(&[instance(m, 0, ADDRESS)], |_| Some(s));
    let base = heap.append(&scene.words);
    let centre: [f32; 3] = core::array::from_fn(|i| (t[0][i] + t[1][i] + t[2][i]) / 3.0);
    let world: [f32; 3] = core::array::from_fn(|r| m[r][3] + dot([m[r][0], m[r][1], m[r][2]], centre));
    let direction = [0.3, 0.2, -0.9];
    let ray = Ray { origin: core::array::from_fn(|i| world[i] - 12.0 * direction[i]), direction, limit: 100.0 };
    let hit = walk(&heap, base, ray, 0xff, 8).0.expect("hit");
    assert!((hit.t - 12.0).abs() < 1e-3, "{hit:?}");
}

#[test]
fn instance_bytes_are_the_d3d12_layout() {
    let mut bytes = [0u8; 64];
    bytes[12..16].copy_from_slice(&7f32.to_le_bytes());
    bytes[48..52].copy_from_slice(&0xff00_0009u32.to_le_bytes());
    bytes[52..56].copy_from_slice(&0x0200_0001u32.to_le_bytes());
    bytes[56..64].copy_from_slice(&0x92d_6001_0000u64.to_le_bytes());
    let i = Instance::read(&bytes);
    assert_eq!(
        (i.to_world[0][3], i.id_and_mask, i.contribution_and_flags, i.structure),
        (7., 0xff00_0009, 0x0200_0001, 0x92d_6001_0000)
    );
}

/// Every record is reached once, parents agree with the children that name
/// them, every box holds its children's and the sizes stay within the bound.
#[test]
fn trees_are_whole() {
    let mut heap = Heap::new();
    let s = one(&mut heap);
    let mut random = Random(0x9e37_79b9);
    for count in [1usize, 2, 3, 4, 5, 6, 16, 17, 63, 64, 65, 1000] {
        let list: Vec<Instance> = (0..count)
            .map(|i| {
                let v = random.vector(100.0);
                instance(at(v[0], v[1], v[2]), i as u32, ADDRESS)
            })
            .collect();
        let scene = write_scene(&list, |_| Some(s));
        let w = &scene.words;
        assert_eq!(scene.active, count);
        assert!(4 * w.len() <= max_bytes(count), "{count}");
        assert_eq!(w[header::BLOCKS] as usize + 1, w.len() / 16);
        let (first, table) = (w[header::NODES] >> 6, w[header::PARENTS] as usize / 4);
        let mut seen = vec![0; count];
        let mut pending = vec![(w[header::ROOT], NONE)];
        while let Some((pointer, parent)) = pending.pop() {
            let at = (pointer >> 3) as usize * 16;
            if pointer & 7 == INSTANCE {
                assert_eq!(w[at + record::PARENT], parent);
                seen[w[at + record::INDEX] as usize] += 1;
                continue;
            }
            assert_eq!(pointer & 7, BOX32);
            assert_eq!(w[table + ((pointer >> 3) - first) as usize], parent);
            let mut used = 0;
            for slot in 0..4 {
                let child = w[at + slot];
                if child == NONE {
                    continue;
                }
                used += 1;
                assert!(child < 1 << 29);
                let f = |at: usize| f32::from_bits(w[at]);
                let outer = Bounds {
                    min: core::array::from_fn(|i| f(at + 4 + 6 * slot + i)),
                    max: core::array::from_fn(|i| f(at + 7 + 6 * slot + i)),
                };
                assert!(outer.valid());
                if child & 7 == BOX32 {
                    let inner = (child >> 3) as usize * 16;
                    for k in (0..4).filter(|&k| w[inner + k] != NONE) {
                        for i in 0..3 {
                            assert!(
                                outer.min[i] <= f(inner + 4 + 6 * k + i) && outer.max[i] >= f(inner + 7 + 6 * k + i)
                            );
                        }
                    }
                } else {
                    let r = (child >> 3) as usize * 16;
                    for i in 0..3 {
                        let centre = f(r + record::TO_WORLD + 4 * i + 3);
                        assert!(outer.min[i] <= centre + s.bounds.min[i] && outer.max[i] >= centre + s.bounds.max[i]);
                    }
                }
                pending.push((child, pointer));
            }
            assert!(used >= 2 || count == 1);
        }
        assert!(seen.iter().all(|&n| n == 1), "{count}");
    }
}

#[test]
fn coincident_instances_still_split() {
    let mut heap = Heap::new();
    let s = one(&mut heap);
    let list: Vec<Instance> = (0..100).map(|i| instance(UNIT, i, ADDRESS)).collect();
    let scene = write_scene(&list, |_| Some(s));
    assert_eq!(scene.active, 100);
    assert_eq!(scene.words, write_scene(&list, |_| Some(s)).words);
}

/// Walks of written scenes agree with testing every triangle, with a stack
/// deep enough to keep everything and with ones that must climb.
#[test]
fn walks_find_what_testing_every_triangle_finds() {
    let mut random = Random(0x8c7a_12d5);
    let mut heap = Heap::new();
    let mut meshes = Vec::new();
    for _ in 0..6 {
        let triangles: Vec<Triangle> = (0..4)
            .map(|_| {
                let c = random.vector(1.5);
                core::array::from_fn(|_| {
                    let v = random.vector(1.0);
                    core::array::from_fn(|i| c[i] + v[i])
                })
            })
            .collect();
        meshes.push((heap.structure(&triangles), triangles));
    }
    let list: Vec<Instance> = (0..300u32)
        .map(|i| {
            let mut m: [[f32; 4]; 3] =
                core::array::from_fn(|_| [random.next(1.), random.next(1.), random.next(1.), random.next(30.)]);
            for (axis, row) in m.iter_mut().enumerate() {
                row[axis] += 2.0;
            }
            if i % 5 == 0 {
                m = at(m[0][3], m[1][3], m[2][3]);
            }
            let mask = if i % 7 == 0 { 0x80 } else { 0x01 };
            Instance {
                to_world: m,
                id_and_mask: mask << 24 | i,
                contribution_and_flags: 0,
                structure: ADDRESS + 256 * u64::from(i % 6),
            }
        })
        .collect();
    let scene = write_scene(&list, |a| meshes.get(((a - ADDRESS) / 256) as usize).map(|m| m.0));
    assert_eq!(scene.active, list.len());
    // Behind a second scene, so that an offset relative to the scene shows.
    heap.append(&write_scene(&list[..3], |_| None).words);
    let base = heap.append(&scene.words);
    assert_ne!(base, 256);
    let (mut hits, mut climbs) = (0, [0; 2]);
    for _ in 0..2000 {
        let origin = random.vector(45.0);
        let target = random.vector(30.0);
        let direction = core::array::from_fn(|i| (target[i] - origin[i]) / 60.0);
        let ray = Ray { origin, direction, limit: 1000.0 };
        for mask in [0x01, 0x80, 0xff] {
            let mut expected: Option<Hit> = None;
            let mut runner_up = f32::INFINITY;
            for (i, inst) in list.iter().enumerate() {
                if inst.id_and_mask >> 24 & mask == 0 {
                    continue;
                }
                let record = scene.words.len() - (list.len() - i) * record::WORDS;
                let f = |k: usize| f32::from_bits(scene.words[record + record::TO_OBJECT + k]);
                let rotate = |v: [f32; 3]| -> [f32; 3] {
                    core::array::from_fn(|r| dot([f(3 + 3 * r), f(4 + 3 * r), f(5 + 3 * r)], v))
                };
                let o = rotate(origin);
                let local =
                    Ray { origin: core::array::from_fn(|k| o[k] + f(k)), direction: rotate(direction), limit: 1000.0 };
                for (primitive, t) in meshes[i % 6].1.iter().enumerate() {
                    if let Some(t) = triangle(&local, t) {
                        let hit = Hit { t, instance: i as u32, primitive: primitive as u32 };
                        if expected.is_none_or(|e| t < e.t) {
                            runner_up = expected.map_or(f32::INFINITY, |e| e.t);
                            expected = Some(hit);
                        } else {
                            runner_up = runner_up.min(t);
                        }
                    }
                }
            }
            for stack in [64, 8, 3] {
                let (found, climbed) = walk(&heap, base, ray, mask, stack);
                assert!(stack != 64 || climbed == 0);
                climbs[usize::from(stack == 3)] += climbed;
                let found = found.map(|h| {
                    let record = base + u64::from(h.instance >> 3) * 64;
                    Hit { instance: heap.word(record + 4 * record::INDEX as u64), ..h }
                });
                match (found, expected) {
                    (Some(f), Some(e)) if f != e => {
                        // Only two triangles at one distance may swap.
                        assert!(f.t == e.t && runner_up == e.t, "stack {stack}: {f:?} {e:?}");
                    }
                    (f, e) => assert_eq!(f, e, "stack {stack}"),
                }
            }
            hits += usize::from(expected.is_some());
        }
    }
    assert!(hits > 500, "{hits} hits");
    assert!(climbs[1] > 1000, "{climbs:?} climbs");
}
