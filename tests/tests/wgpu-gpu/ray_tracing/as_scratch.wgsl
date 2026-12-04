enable wgpu_ray_query;

@group(0) @binding(0)
var acc_struct: acceleration_structure;

// Per ray: the instance hit (or 0xFFFFFFFF), and the hit distance.
@group(0) @binding(1)
var<storage, read_write> out: array<vec2<u32>>;

// Ray `i` starts at x = 10 * i and goes along +z, towards instance `i`.
@workgroup_size(1)
@compute
fn trace(@builtin(global_invocation_id) id: vec3<u32>) {
    var rq: ray_query;
    let origin = vec3f(10.0 * f32(id.x), 0.3, 0.0);
    rayQueryInitialize(&rq, acc_struct, RayDesc(0u, 0xFFu, 0.0, 100.0, origin, vec3f(0.0, 0.0, 1.0)));
    rayQueryProceed(&rq);
    let hit = rayQueryGetCommittedIntersection(&rq);
    if hit.kind == RAY_QUERY_INTERSECTION_NONE {
        out[id.x] = vec2u(0xFFFFFFFFu, 0u);
    } else {
        out[id.x] = vec2u(hit.instance_index, bitcast<u32>(hit.t));
    }
}
