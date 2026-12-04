//! BLAS updates (`AccelerationStructureBuildMode::Update`): a refit follows the
//! moved vertices, in the command buffer of its build or in later
//! submissions, and is refused without `ALLOW_UPDATE`, before any build, or
//! from a build of other geometries.

use std::sync::mpsc;

use crate::ray_tracing::acceleration_structure_limits;
use wgpu::util::{BufferInitDescriptor, DeviceExt};
use wgpu::*;
use wgpu_test::{
    fail, gpu_test, GpuTestConfiguration, GpuTestInitializer, TestParameters, TestingContext,
};

pub fn all_tests(tests: &mut Vec<GpuTestInitializer>) {
    tests.extend([
        BLAS_UPDATE_FOLLOWS_VERTICES,
        BLAS_UPDATE_WITHOUT_ALLOW_UPDATE,
        BLAS_UPDATE_BEFORE_BUILD,
        BLAS_UPDATE_FROM_OTHER_GEOMETRY,
    ]);
}

const CELLS: u32 = 16;

/// A square from -1 to 1 in x and y, at height `z`, cut into `CELLS` x
/// `CELLS` cells of two triangles.
fn grid(z: f32) -> Vec<[f32; 3]> {
    let step = 2.0 / CELLS as f32;
    let mut vertices = Vec::with_capacity((CELLS * CELLS * 6) as usize);
    for y in 0..CELLS {
        for x in 0..CELLS {
            let (x0, y0) = (-1.0 + x as f32 * step, -1.0 + y as f32 * step);
            let (x1, y1) = (x0 + step, y0 + step);
            vertices.extend([
                [x0, y0, z],
                [x1, y0, z],
                [x1, y1, z],
                [x0, y0, z],
                [x1, y1, z],
                [x0, y1, z],
            ]);
        }
    }
    vertices
}

struct Mesh {
    /// Two vertex buffers: an update may read other buffers than its build.
    vertices: [Buffer; 2],
    size: BlasTriangleGeometrySizeDescriptor,
    blas: Blas,
}

impl Mesh {
    fn new(ctx: &TestingContext, flags: AccelerationStructureFlags) -> Self {
        let size = BlasTriangleGeometrySizeDescriptor {
            vertex_format: VertexFormat::Float32x3,
            vertex_count: CELLS * CELLS * 6,
            index_format: None,
            index_count: None,
            flags: AccelerationStructureGeometryFlags::OPAQUE,
        };
        let blas = ctx.device.create_blas(
            &CreateBlasDescriptor {
                label: Some("grid"),
                flags: AccelerationStructureFlags::PREFER_FAST_BUILD | flags,
            },
            BlasGeometrySizeDescriptors::Triangles {
                descriptors: vec![size.clone()],
            },
        );
        let vertices = [0, 1].map(|_| {
            ctx.device.create_buffer_init(&BufferInitDescriptor {
                label: Some("grid vertices"),
                contents: bytemuck::cast_slice(&grid(0.0)),
                usage: BufferUsages::BLAS_INPUT | BufferUsages::COPY_DST,
            })
        });
        Self {
            vertices,
            size,
            blas,
        }
    }

    /// Moves the grid of vertex buffer `buffer` to height `z`.
    fn move_to(&self, ctx: &TestingContext, buffer: usize, z: f32) {
        ctx.queue
            .write_buffer(&self.vertices[buffer], 0, bytemuck::cast_slice(&grid(z)));
    }

    fn entry<'a>(
        &'a self,
        size: &'a BlasTriangleGeometrySizeDescriptor,
        buffer: usize,
        mode: AccelerationStructureBuildMode,
    ) -> BlasBuildEntry<'a> {
        BlasBuildEntry {
            blas: &self.blas,
            geometry: BlasGeometries::TriangleGeometries(vec![BlasTriangleGeometry {
                size,
                vertex_buffer: &self.vertices[buffer],
                first_vertex: 0,
                vertex_stride: size_of::<[f32; 3]>() as BufferAddress,
                index_buffer: None,
                first_index: None,
                transform_buffer: None,
                transform_buffer_offset: None,
            }]),
            mode,
        }
    }

    fn build(
        &self,
        ctx: &TestingContext,
        buffer: usize,
        mode: AccelerationStructureBuildMode,
    ) -> CommandEncoder {
        self.build_sized(ctx, &self.size, buffer, mode)
    }

    fn build_sized(
        &self,
        ctx: &TestingContext,
        size: &BlasTriangleGeometrySizeDescriptor,
        buffer: usize,
        mode: AccelerationStructureBuildMode,
    ) -> CommandEncoder {
        let mut encoder = ctx
            .device
            .create_command_encoder(&CommandEncoderDescriptor::default());
        encoder.build_acceleration_structures([&self.entry(size, buffer, mode)], []);
        encoder
    }
}

/// Traces one ray along +z through the TLAS and reads back where it hit.
struct Tracer {
    tlas: Tlas,
    pipeline: ComputePipeline,
    bind_group: BindGroup,
    out: Buffer,
    readback: Buffer,
}

impl Tracer {
    fn new(ctx: &TestingContext, mesh: &Mesh) -> Self {
        // the instance is 5 above the grid's own height
        let mut tlas = ctx.device.create_tlas(&CreateTlasDescriptor {
            label: Some("TLAS"),
            max_instances: 1,
            flags: AccelerationStructureFlags::PREFER_FAST_TRACE,
        });
        tlas[0] = Some(TlasInstance::new(
            &mesh.blas,
            [1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 5.0],
            0,
            0xFF,
        ));
        let out = ctx.device.create_buffer(&BufferDescriptor {
            label: Some("hit"),
            size: size_of::<[u32; 2]>() as BufferAddress,
            usage: BufferUsages::STORAGE | BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let readback = ctx.device.create_buffer(&BufferDescriptor {
            label: Some("hit readback"),
            size: out.size(),
            usage: BufferUsages::MAP_READ | BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let shader = ctx
            .device
            .create_shader_module(include_wgsl!("as_update.wgsl"));
        let pipeline = ctx
            .device
            .create_compute_pipeline(&ComputePipelineDescriptor {
                label: None,
                layout: None,
                module: &shader,
                entry_point: Some("trace"),
                compilation_options: Default::default(),
                cache: None,
            });
        let bind_group = ctx.device.create_bind_group(&BindGroupDescriptor {
            label: None,
            layout: &pipeline.get_bind_group_layout(0),
            entries: &[
                BindGroupEntry {
                    binding: 0,
                    resource: BindingResource::AccelerationStructure(&tlas),
                },
                BindGroupEntry {
                    binding: 1,
                    resource: BindingResource::Buffer(out.as_entire_buffer_binding()),
                },
            ],
        });
        Self {
            tlas,
            pipeline,
            bind_group,
            out,
            readback,
        }
    }

    /// Asserts that the ray hits the grid at distance `t`.
    fn check(&self, ctx: &TestingContext, t: f32, round: &str) {
        let mut encoder = ctx
            .device
            .create_command_encoder(&CommandEncoderDescriptor::default());
        encoder.build_acceleration_structures([], [&self.tlas]);
        {
            let mut pass = encoder.begin_compute_pass(&ComputePassDescriptor::default());
            pass.set_pipeline(&self.pipeline);
            pass.set_bind_group(0, Some(&self.bind_group), &[]);
            pass.dispatch_workgroups(1, 1, 1);
        }
        encoder.copy_buffer_to_buffer(&self.out, 0, &self.readback, 0, self.out.size());
        ctx.queue.submit([encoder.finish()]);

        let (send, recv) = mpsc::channel();
        self.readback.map_async(MapMode::Read, .., move |res| {
            res.unwrap();
            send.send(()).unwrap()
        });
        ctx.device.poll(PollType::wait_indefinitely()).unwrap();
        recv.recv().unwrap();
        {
            let range = self.readback.get_mapped_range(..).unwrap();
            let hit: &[[u32; 2]] = bytemuck::cast_slice(&range);
            let [instance, hit_t] = hit[0];
            assert_eq!(instance, 0, "{round}: no hit");
            let hit_t = f32::from_bits(hit_t);
            assert!(
                (hit_t - t).abs() < 1e-3,
                "{round}: hit at t = {hit_t}, not {t}"
            );
        }
        self.readback.unmap();
    }
}

fn parameters() -> TestParameters {
    TestParameters::default()
        .test_features_limits()
        .limits(acceleration_structure_limits())
        .features(Features::EXPERIMENTAL_RAY_QUERY)
}

#[gpu_test]
static BLAS_UPDATE_FOLLOWS_VERTICES: GpuTestConfiguration = GpuTestConfiguration::new()
    .parameters(parameters())
    .run_sync(blas_update_follows_vertices);

fn blas_update_follows_vertices(ctx: TestingContext) {
    use AccelerationStructureBuildMode::{Build, Update};
    let mesh = Mesh::new(&ctx, AccelerationStructureFlags::ALLOW_UPDATE);
    let tracer = Tracer::new(&ctx, &mesh);

    ctx.queue.submit([mesh.build(&ctx, 0, Build).finish()]);
    tracer.check(&ctx, 5.0, "build");

    // an update in a later submission, from the same buffer
    mesh.move_to(&ctx, 0, 2.0);
    ctx.queue.submit([mesh.build(&ctx, 0, Update).finish()]);
    tracer.check(&ctx, 7.0, "update");

    // updates from the other buffer, twice in a row
    mesh.move_to(&ctx, 1, -1.0);
    ctx.queue.submit([mesh.build(&ctx, 1, Update).finish()]);
    tracer.check(&ctx, 4.0, "update from another buffer");
    mesh.move_to(&ctx, 1, 1.5);
    ctx.queue.submit([mesh.build(&ctx, 1, Update).finish()]);
    tracer.check(&ctx, 6.5, "second update");

    // a build and its update in one command buffer
    mesh.move_to(&ctx, 0, 0.0);
    mesh.move_to(&ctx, 1, 3.0);
    let mut encoder = mesh.build(&ctx, 0, Build);
    encoder.build_acceleration_structures([&mesh.entry(&mesh.size, 1, Update)], []);
    ctx.queue.submit([encoder.finish()]);
    tracer.check(&ctx, 8.0, "build and update in one command buffer");

    // a build and its update in two command buffers of one submission
    mesh.move_to(&ctx, 0, -2.0);
    mesh.move_to(&ctx, 1, 0.5);
    ctx.queue.submit([
        mesh.build(&ctx, 0, Build).finish(),
        mesh.build(&ctx, 1, Update).finish(),
    ]);
    tracer.check(&ctx, 5.5, "build and update in one submission");
}

#[gpu_test]
static BLAS_UPDATE_WITHOUT_ALLOW_UPDATE: GpuTestConfiguration = GpuTestConfiguration::new()
    .parameters(parameters())
    .run_sync(blas_update_without_allow_update);

fn blas_update_without_allow_update(ctx: TestingContext) {
    let mesh = Mesh::new(&ctx, AccelerationStructureFlags::empty());
    ctx.queue.submit([mesh
        .build(&ctx, 0, AccelerationStructureBuildMode::Build)
        .finish()]);
    let encoder = mesh.build(&ctx, 0, AccelerationStructureBuildMode::Update);
    fail(&ctx.device, || encoder.finish(), Some("ALLOW_UPDATE"));
}

#[gpu_test]
static BLAS_UPDATE_BEFORE_BUILD: GpuTestConfiguration = GpuTestConfiguration::new()
    .parameters(parameters())
    .run_sync(blas_update_before_build);

fn blas_update_before_build(ctx: TestingContext) {
    let mesh = Mesh::new(&ctx, AccelerationStructureFlags::ALLOW_UPDATE);
    let update = mesh
        .build(&ctx, 0, AccelerationStructureBuildMode::Update)
        .finish();
    fail(
        &ctx.device,
        || ctx.queue.submit([update]),
        Some("is updated, but it was not built"),
    );

    // nor from a build recorded first but submitted after it
    let build = mesh
        .build(&ctx, 0, AccelerationStructureBuildMode::Build)
        .finish();
    let update = mesh
        .build(&ctx, 0, AccelerationStructureBuildMode::Update)
        .finish();
    fail(
        &ctx.device,
        || ctx.queue.submit([update, build]),
        Some("is updated, but it was not built"),
    );
}

#[gpu_test]
static BLAS_UPDATE_FROM_OTHER_GEOMETRY: GpuTestConfiguration = GpuTestConfiguration::new()
    .parameters(parameters())
    .run_sync(blas_update_from_other_geometry);

fn blas_update_from_other_geometry(ctx: TestingContext) {
    let mesh = Mesh::new(&ctx, AccelerationStructureFlags::ALLOW_UPDATE);
    // built from half the vertices, then updated from all of them
    let half = BlasTriangleGeometrySizeDescriptor {
        vertex_count: mesh.size.vertex_count / 2,
        ..mesh.size.clone()
    };
    ctx.queue.submit([mesh
        .build_sized(&ctx, &half, 0, AccelerationStructureBuildMode::Build)
        .finish()]);
    let update = mesh
        .build(&ctx, 0, AccelerationStructureBuildMode::Update)
        .finish();
    fail(
        &ctx.device,
        || ctx.queue.submit([update]),
        Some("its last build had different inputs"),
    );
}
