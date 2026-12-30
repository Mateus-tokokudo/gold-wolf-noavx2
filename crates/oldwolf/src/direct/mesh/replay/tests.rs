use super::*;

#[test]
fn indirect_windows_cover_every_group_and_fit() {
    for (v, i) in [(16, 12), (129 * 128, 128 * 12), (257 * 256, 256 * 12)] {
        let old = MAX_INDIRECT_GROUPS.min(((REPLAY_POOL_BUDGET - 32) / (v + i)) as u32);
        let window = indirect_window(v + i, MAX_INDIRECT_GROUPS);
        let n = u64::from(window);
        let pool = (v * n).next_multiple_of(16) + (i * n).next_multiple_of(16);
        assert!(
            pool + (2 << 20) + (u64::from(MAX_X) * u64::from(DRAW_BYTES)).next_multiple_of(16)
                <= REPLAY_SCRATCH_BYTES
        );
        assert!(window >= old);
        for total in [0, 1, window - 1, window, window + 1, MAX_INDIRECT_GROUPS] {
            let indices = (0..MAX_INDIRECT_GROUPS)
                .step_by(window as usize)
                .flat_map(|first| first..first + total.saturating_sub(first).min(window));
            assert!(indices.eq(0..total.min(MAX_INDIRECT_GROUPS)));
        }
        println!(
            "group_bytes={} old={old} new={window} windows={}->{}",
            v + i,
            MAX_INDIRECT_GROUPS.div_ceil(old),
            MAX_INDIRECT_GROUPS.div_ceil(window)
        );
    }
}

#[test]
#[ignore = "offline comparison against the Vulkan replay_dispatch shader"]
fn direct_headers_match_device_planner() -> Result<()> {
    use vk::{AccessFlags2 as A, PipelineStageFlags2 as S};
    let gpu = Gpu::open()?;
    let d = &gpu.device;
    let stage = vk::ShaderStageFlags::COMPUTE;
    let ranges = [vk::PushConstantRange::default().stage_flags(stage).size(48)];
    let layout = unsafe {
        d.create_pipeline_layout(
            &vk::PipelineLayoutCreateInfo::default().push_constant_ranges(&ranges),
            None,
        )?
    };
    let words = ash::util::read_spv(&mut std::io::Cursor::new(DISPATCH_SPV))?;
    let pipeline = create_pipeline(
        &gpu,
        layout,
        vk::PipelineCache::null(),
        &words,
        c"replay_dispatch",
        vk::PipelineCreateFlags::empty(),
    )?;
    let pool = unsafe {
        d.create_command_pool(
            &vk::CommandPoolCreateInfo::default().queue_family_index(gpu.family),
            None,
        )?
    };
    let cmd = unsafe {
        d.allocate_command_buffers(
            &vk::CommandBufferAllocateInfo::default()
                .command_pool(pool)
                .command_buffer_count(1),
        )?[0]
    };
    let fence = unsafe { d.create_fence(&vk::FenceCreateInfo::default(), None)? };
    let scratch = allocate(&gpu, 8 << 20)?;
    let output = Buffer::new(&gpu, 1 << 20, Placement::Mapped)?;
    // The last case has room for 13 of the 27 groups of its last job.
    for (count, short) in [(1, false), (16, false), (512, false), (16, true)] {
        let headers = count * JOB_BYTES;
        let draws = headers + count * u64::from(HEADER_BYTES);
        let draw_stride = (27 * u64::from(DRAW_BYTES)).next_multiple_of(16);
        let vertex_start = draws + draw_stride * count;
        let mut vertex = vertex_start;
        let mut jobs = Vec::new();
        // Title records: none, console style (X, 0, 0), and (X, 1, 1).
        let arguments = scratch.size - 16 * count;
        let mut records = Vec::new();
        let mut expected = Vec::new();
        let mut room = 0;
        for i in 0..count {
            let groups = if i % 7 == 6 { 0 } else { 27 };
            let draw = draws + i * draw_stride;
            let args = if i % 3 == 0 { 0 } else { scratch.address + arguments + 16 * i };
            jobs.extend(push_bytes(
                &[args, scratch.address + draw],
                &[27, 144, 36, 0, 0, 27, 0x0010_0000, 1],
            ).iter().copied().enumerate().map(|(at, byte)| {
                // A job without a record takes its group count from the host.
                if args == 0 && at == 16 { groups as u8 } else { byte }
            }));
            let one = u32::from(i % 3 == 2);
            for word in [groups, one, one, 0] {
                records.extend(word.to_le_bytes());
            }
            let groups = if short && i + 1 == count {
                room = vertex - vertex_start + 32 + 13 * 180;
                13
            } else {
                groups
            };
            expected.extend(direct_header(scratch.address, vertex, draw, groups, 144)?);
            vertex += u64::from(groups) * 144 + (u64::from(groups) * 36).next_multiple_of(16);
        }
        let log = arguments - 4096;
        assert!(vertex + 32 <= log);
        if !short {
            room = log - vertex_start;
        }
        let log_at = scratch.address + log;
        let push = push_bytes(
            &[
                scratch.address,
                scratch.address + headers,
                scratch.address + vertex_start,
                scratch.address,
            ],
            &[room as u32, count as u32, log_at as u32, (log_at >> 32) as u32],
        );
        for cpu in [false, true] {
            unsafe {
                let sync = |src, access, dst, next| {
                    crate::copy_backing::barrier(d, cmd, src, access, dst, next)
                };
                d.begin_command_buffer(cmd, &vk::CommandBufferBeginInfo::default())?;
                d.cmd_fill_buffer(cmd, scratch.handle, 0, vertex_start, 0x55555555);
                d.cmd_fill_buffer(cmd, scratch.handle, log, 4096, 0);
                sync(
                    S::ALL_TRANSFER,
                    A::TRANSFER_WRITE,
                    S::ALL_TRANSFER,
                    A::TRANSFER_WRITE,
                );
                if cpu {
                    d.cmd_update_buffer(cmd, scratch.handle, headers, &expected);
                    d.cmd_fill_buffer(cmd, scratch.handle, draws, vertex_start - draws, 0);
                } else {
                    d.cmd_update_buffer(cmd, scratch.handle, 0, &jobs);
                    d.cmd_update_buffer(cmd, scratch.handle, arguments, &records);
                    sync(
                        S::ALL_TRANSFER,
                        A::TRANSFER_WRITE,
                        S::COMPUTE_SHADER,
                        A::SHADER_STORAGE_READ | A::SHADER_STORAGE_WRITE,
                    );
                    d.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, pipeline);
                    d.cmd_push_constants(cmd, layout, stage, 0, &push);
                    d.cmd_dispatch(cmd, 1, 1, 1);
                }
                sync(S::ALL_COMMANDS, A::MEMORY_WRITE, S::COPY, A::TRANSFER_READ);
                let region = [vk::BufferCopy::default()
                    .src_offset(headers)
                    .size(vertex_start - headers)];
                d.cmd_copy_buffer(cmd, scratch.handle, output.handle, &region);
                let region = [vk::BufferCopy::default().src_offset(log).dst_offset(output.size - 64).size(64)];
                d.cmd_copy_buffer(cmd, scratch.handle, output.handle, &region);
                sync(S::COPY, A::TRANSFER_WRITE, S::HOST, A::HOST_READ);
                d.end_command_buffer(cmd)?;
                let commands = [vk::CommandBufferSubmitInfo::default().command_buffer(cmd)];
                let mut times = Vec::new();
                for iter in 0..24 {
                    let start = std::time::Instant::now();
                    d.queue_submit2(
                        gpu.queue,
                        &[vk::SubmitInfo2::default().command_buffer_infos(&commands)],
                        fence,
                    )?;
                    d.wait_for_fences(&[fence], true, u64::MAX)?;
                    if iter >= 3 {
                        times.push(start.elapsed());
                    }
                    d.reset_fences(&[fence])?;
                }
                times.sort_unstable();
                println!(
                    "jobs={count} cpu_headers={cpu} p50={:?} p90={:?}",
                    times[10], times[18]
                );
                let data = std::slice::from_raw_parts(
                    output.mapping().unwrap().as_ptr().cast::<u8>(),
                    (vertex_start - headers) as usize,
                );
                let logged = std::slice::from_raw_parts(
                    output.mapping().unwrap().as_ptr().cast::<u8>().add(output.size as usize - 64).cast::<u32>(), 16,
                );
                if short && !cpu {
                    println!("full pool | log={logged:?} room={room} last header={:?}", &data[expected.len() - 48..expected.len()]);
                    assert_eq!((logged[0], &logged[5..8], logged[11]), (1, &[3, 4, 27][..], 13));
                } else {
                    assert_eq!(logged[0], 0);
                }
                for (idx, header) in expected.chunks_exact(HEADER_BYTES as usize).enumerate() {
                    let start = idx * HEADER_BYTES as usize;
                    assert_eq!(&data[start..start + 40], &header[..40]);
                    let draw = expected.len() + idx * draw_stride as usize;
                    let len = header[0] as usize * DRAW_BYTES as usize;
                    assert!(data[draw..draw + len].iter().all(|&b| b == 0));
                }
                d.reset_command_pool(pool, vk::CommandPoolResetFlags::empty())?;
            }
        }
    }
    unsafe {
        d.destroy_command_pool(pool, None);
        d.destroy_fence(fence, None);
        d.destroy_pipeline(pipeline, None);
        d.destroy_pipeline_layout(layout, None);
    }
    Ok(())
}
