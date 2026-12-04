//! Builds that share the device's acceleration structure build scratch
//! buffer: in several command buffers, submitted in another order than they
//! were recorded, with a build that makes the shared buffer grow while the
//! command buffers recorded before still use the smaller one.

use std::sync::mpsc;

use crate::ray_tracing::acceleration_structure_limits;
use wgpu::util::{BufferInitDescriptor, DeviceExt};
use wgpu::*;
use wgpu_test::{
    apply, gpu_test, GpuTestConfiguration, GpuTestInitializer, TestParameters, TestingContext,
};

pub fn all_tests(tests: &mut Vec<GpuTestInitializer>) {
    tests.push(SHARED_SCRATCH_BUILDS);
}

/// Grid cells per side of each BLAS: the third one needs far more scratch
/// than the others, so the shared buffer grows when it is recorded.
const CELLS: [u32; 4] = [1, 64, 256, 16];

struct Mesh {
    vertices: Buffer,
    size: BlasTriangleGeometrySizeDescriptor,
    blas: Blas,
}

impl Mesh {
    /// A square from -1 to 1 in x and y, at z = 0, cut into `cells` x `cells`
    /// cells of two triangles.
    fn new(ctx: &TestingContext, cells: u32) -> Self {
        let step = 2.0 / cells as f32;
        let mut vertices = Vec::with_capacity((cells * cells * 6) as usize);
        for y in 0..cells {
            for x in 0..cells {
                let (x0, y0) = (-1.0 + x as f32 * step, -1.0 + y as f32 * step);
                let (x1, y1) = (x0 + step, y0 + step);
                vertices.extend([
                    [x0, y0, 0.0],
                    [x1, y0, 0.0],
                    [x1, y1, 0.0],
                    [x0, y0, 0.0],
                    [x1, y1, 0.0],
                    [x0, y1, 0.0f32],
                ]);
            }
        }
        let size = BlasTriangleGeometrySizeDescriptor {
            vertex_format: VertexFormat::Float32x3,
            vertex_count: vertices.len() as u32,
            index_format: None,
            index_count: None,
            flags: AccelerationStructureGeometryFlags::OPAQUE,
        };
        let blas = ctx.device.create_blas(
            &CreateBlasDescriptor {
                label: Some("grid"),
                flags: AccelerationStructureFlags::PREFER_FAST_TRACE,
            },
            BlasGeometrySizeDescriptors::Triangles {
                descriptors: vec![size.clone()],
            },
        );
        let vertices = ctx.device.create_buffer_init(&BufferInitDescriptor {
            label: Some("grid vertices"),
            contents: bytemuck::cast_slice(&vertices),
            usage: BufferUsages::BLAS_INPUT,
        });
        Self {
            vertices,
            size,
            blas,
        }
    }

    fn entry(&self) -> BlasBuildEntry<'_> {
        BlasBuildEntry {
            blas: &self.blas,
            geometry: BlasGeometries::TriangleGeometries(vec![BlasTriangleGeometry {
                size: &self.size,
                vertex_buffer: &self.vertices,
                first_vertex: 0,
                vertex_stride: size_of::<[f32; 3]>() as BufferAddress,
                index_buffer: None,
                first_index: None,
                transform_buffer: None,
                transform_buffer_offset: None,
            }]),
            mode: AccelerationStructureBuildMode::Build,
        }
    }
}

#[apply(gpu_test!)]
static SHARED_SCRATCH_BUILDS: GpuTestConfiguration = GpuTestConfiguration::new()
    .parameters(
        TestParameters::default()
            .test_features_limits()
            .limits(acceleration_structure_limits())
            .features(Features::EXPERIMENTAL_RAY_QUERY),
    )
    .run_sync(shared_scratch_builds);

fn shared_scratch_builds(ctx: TestingContext) {
    let meshes: Vec<Mesh> = CELLS.iter().map(|&c| Mesh::new(&ctx, c)).collect();

    // Instance `i` at x = 10 * i, z = 5: ray `i` of the shader hits it at t = 5.
    let mut tlas = ctx.device.create_tlas(&CreateTlasDescriptor {
        label: Some("TLAS"),
        max_instances: meshes.len() as u32,
        flags: AccelerationStructureFlags::PREFER_FAST_TRACE,
    });
    for (i, mesh) in meshes.iter().enumerate() {
        tlas[i] = Some(TlasInstance::from_blas_transformed(
            &mesh.blas,
            [
                1.0,
                0.0,
                0.0,
                10.0 * i as f32,
                0.0,
                1.0,
                0.0,
                0.0,
                0.0,
                0.0,
                1.0,
                5.0,
            ],
        ));
    }

    let out = ctx.device.create_buffer(&BufferDescriptor {
        label: Some("hits"),
        size: (meshes.len() * size_of::<[u32; 2]>()) as BufferAddress,
        usage: BufferUsages::STORAGE | BufferUsages::COPY_SRC,
        mapped_at_creation: false,
    });
    let readback = ctx.device.create_buffer(&BufferDescriptor {
        label: Some("hits readback"),
        size: out.size(),
        usage: BufferUsages::MAP_READ | BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let shader = ctx
        .device
        .create_shader_module(include_wgsl!("as_scratch.wgsl"));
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

    let build = |blases: &[&Mesh]| {
        let mut encoder = ctx
            .device
            .create_command_encoder(&CommandEncoderDescriptor::default());
        let entries: Vec<_> = blases.iter().map(|m| m.entry()).collect();
        encoder.build_acceleration_structures(entries.iter(), []);
        encoder.finish()
    };

    let check = |round: &str| {
        let mut encoder = ctx
            .device
            .create_command_encoder(&CommandEncoderDescriptor::default());
        encoder.build_acceleration_structures(
            [],
            [&TlasBuildEntry {
                tlas: &tlas,
                mode: AccelerationStructureBuildMode::Build,
            }],
        );
        {
            let mut pass = encoder.begin_compute_pass(&ComputePassDescriptor::default());
            pass.set_pipeline(&pipeline);
            pass.set_bind_group(0, Some(&bind_group), &[]);
            pass.dispatch_workgroups(meshes.len() as u32, 1, 1);
        }
        encoder.copy_buffer_to_buffer(&out, 0, &readback, 0, out.size());
        ctx.queue.submit([encoder.finish()]);

        let (send, recv) = mpsc::channel();
        readback.map_async(MapMode::Read, .., move |res| {
            res.unwrap();
            send.send(()).unwrap()
        });
        ctx.device.poll(PollType::wait_indefinitely()).unwrap();
        recv.recv().unwrap();
        {
            let range = readback.get_mapped_range(..).unwrap();
            let hits: &[[u32; 2]] = bytemuck::cast_slice(&range);
            for (i, &[instance, t]) in hits.iter().enumerate() {
                assert_eq!(
                    instance, i as u32,
                    "{round}: ray {i} hit instance {instance}"
                );
                let t = f32::from_bits(t);
                assert!((t - 5.0).abs() < 1e-3, "{round}: ray {i} hit at t = {t}");
            }
        }
        readback.unmap();
    };

    // Recorded small, large (the shared buffer grows), small; submitted in
    // another order, the first one after the one that replaced its buffer.
    let small = build(&[&meshes[0], &meshes[1]]);
    let large = build(&[&meshes[2]]);
    let last = build(&[&meshes[3]]);
    ctx.queue.submit([large, last, small]);
    check("first builds");

    // Again, every build reusing the grown buffer: in one submission, and in
    // separate ones.
    ctx.queue
        .submit([build(&[&meshes[3], &meshes[2], &meshes[1], &meshes[0]])]);
    check("builds in one command buffer");
    for mesh in &meshes {
        ctx.queue.submit([build(&[mesh])]);
    }
    check("builds in separate submissions");
}
