use anyhow::{Context, Result, anyhow, ensure};
use ash::vk;

use crate::{
    gpu::Gpu,
    memory::{Buffer, Placement},
    pipeline_cache::PipelineCache,
    record::{BufferSpan, Packet, Recording},
};

const WORDS: u32 = 256 * 1024;
pub(crate) const BYTES: usize = WORDS as usize * 4;
const SAMPLES: u32 = 9;
const SPIRV: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/oldwolf_memory_probe.spv"));

pub(crate) fn run() -> Result<()> {
    let gpu = Gpu::open()?;
    let mut probe = Probe::new(&gpu)?;
    probe.measure("device-local control", Placement::Local)?;
    probe.measure("Vulkan-mapped coherent control", Placement::Mapped)?;
    probe.measure("VirtualAlloc host import", Placement::ImportedPrivate)?;
    probe.measure(
        "SEC_RESERVE section imported through a stable view, accessed via title alias",
        Placement::ImportedSection,
    )?;
    println!(
        "oldwolf memory probe passed | original Windows pointer verified | no staging copies in host-import case"
    );
    Ok(())
}

pub(crate) fn run_cache() -> Result<()> {
    let path = std::env::current_exe()?.with_file_name("oldwolf-memory-probe.pso-cache");
    let gpu = Gpu::open()?;
    ensure!(
        gpu.pipeline_cache_control,
        "driver does not expose pipeline creation cache control"
    );
    let cache = PipelineCache::open(&gpu, &path)?;
    println!(
        "oldwolf pipeline cache restored {} bytes",
        cache.restored_bytes
    );
    if cache.restored_bytes != 0
        && let Some(mut probe) = Probe::build(&gpu, cache.handle, true)?
    {
        let mut buffer = Buffer::new(&gpu, (2 * BYTES) as u64, Placement::Mapped)?;
        let salt = 0x09f9_1102;
        // SAFETY: this new coherent buffer is CPU-owned.
        seed(unsafe { buffer.host_words() }, 1);
        probe.submit(&buffer, None, salt)?;
        // SAFETY: the queue finished and transferred ownership to the host.
        verify_words(unsafe { buffer.host_words() }, 1, salt)?;
        println!("oldwolf pipeline cache hit | cache-only pipeline executed and verified");
        return Ok(());
    }
    println!("oldwolf pipeline cache build | creating pipeline offline");
    Probe::build(&gpu, cache.handle, false)?
        .context("driver returned a compile-required status with compilation allowed")?;
    println!("oldwolf pipeline cache saved {} bytes", cache.save()?);
    Ok(())
}

struct Probe<'a> {
    gpu: &'a std::sync::Arc<Gpu>,
    pool: vk::CommandPool,
    command: vk::CommandBuffer,
    semaphore: vk::Semaphore,
    layout: vk::PipelineLayout,
    pipeline: vk::Pipeline,
    queries: vk::QueryPool,
    point: u64,
}

impl<'a> Probe<'a> {
    fn new(gpu: &'a std::sync::Arc<Gpu>) -> Result<Self> {
        Self::build(gpu, vk::PipelineCache::null(), false)?
            .context("Oldwolf pipeline creation unexpectedly required a compile")
    }

    fn build(
        gpu: &'a std::sync::Arc<Gpu>,
        cache: vk::PipelineCache,
        cache_only: bool,
    ) -> Result<Option<Self>> {
        let mut probe = Self {
            gpu,
            pool: vk::CommandPool::null(),
            command: vk::CommandBuffer::null(),
            semaphore: vk::Semaphore::null(),
            layout: vk::PipelineLayout::null(),
            pipeline: vk::Pipeline::null(),
            queries: vk::QueryPool::null(),
            point: 0,
        };
        let device = &gpu.device;
        let spirv =
            ash::util::read_spv(&mut std::io::Cursor::new(SPIRV)).context("read Oldwolf SPIR-V")?;
        let ranges = [vk::PushConstantRange {
            stage_flags: vk::ShaderStageFlags::COMPUTE,
            offset: 0,
            size: 24,
        }];
        // SAFETY: every creation uses live parents, and Probe releases partial state on failure.
        unsafe {
            probe.pool = device.create_command_pool(
                &vk::CommandPoolCreateInfo::default().queue_family_index(gpu.family),
                None,
            )?;
            probe.command = device.allocate_command_buffers(
                &vk::CommandBufferAllocateInfo::default()
                    .command_pool(probe.pool)
                    .command_buffer_count(1),
            )?[0];
            let mut timeline =
                vk::SemaphoreTypeCreateInfo::default().semaphore_type(vk::SemaphoreType::TIMELINE);
            probe.semaphore = device.create_semaphore(
                &vk::SemaphoreCreateInfo::default().push_next(&mut timeline),
                None,
            )?;
            probe.layout = device.create_pipeline_layout(
                &vk::PipelineLayoutCreateInfo::default().push_constant_ranges(&ranges),
                None,
            )?;
            probe.queries = device.create_query_pool(
                &vk::QueryPoolCreateInfo::default()
                    .query_type(vk::QueryType::TIMESTAMP)
                    .query_count(2),
                None,
            )?;
            let module = device
                .create_shader_module(&vk::ShaderModuleCreateInfo::default().code(&spirv), None)?;
            let stage = vk::PipelineShaderStageCreateInfo::default()
                .stage(vk::ShaderStageFlags::COMPUTE)
                .module(module)
                .name(c"main");
            let mut feedback = vk::PipelineCreationFeedback::default();
            let mut report = vk::PipelineCreationFeedbackCreateInfo::default()
                .pipeline_creation_feedback(&mut feedback);
            let flags = if cache_only {
                vk::PipelineCreateFlags::FAIL_ON_PIPELINE_COMPILE_REQUIRED
            } else {
                vk::PipelineCreateFlags::empty()
            };
            let info = vk::ComputePipelineCreateInfo::default()
                .stage(stage)
                .layout(probe.layout)
                .flags(flags)
                .push_next(&mut report);
            let result = device.create_compute_pipelines(cache, &[info], None);
            device.destroy_shader_module(module, None);
            probe.pipeline = match result {
                Ok(pipelines) => pipelines[0],
                Err((pipelines, error)) => {
                    for pipeline in pipelines.into_iter().filter(|&p| p != vk::Pipeline::null()) {
                        device.destroy_pipeline(pipeline, None);
                    }
                    if error == vk::Result::PIPELINE_COMPILE_REQUIRED {
                        return Ok(None);
                    }
                    return Err(anyhow!(error).context("compile Oldwolf compute pipeline"));
                }
            };
            if cache != vk::PipelineCache::null() {
                let valid = feedback
                    .flags
                    .contains(vk::PipelineCreationFeedbackFlags::VALID);
                let hit = feedback
                    .flags
                    .contains(vk::PipelineCreationFeedbackFlags::APPLICATION_PIPELINE_CACHE_HIT);
                println!(
                    "oldwolf pipeline | cache-only={cache_only} | app-cache-hit={:?} | duration-ns={:?}",
                    valid.then_some(hit),
                    valid.then_some(feedback.duration)
                );
            }
        }
        Ok(Some(probe))
    }

    fn measure(&mut self, name: &str, placement: Placement) -> Result<()> {
        let mut host = Buffer::new(
            self.gpu,
            (2 * BYTES) as u64,
            if placement == Placement::Local {
                Placement::Mapped
            } else {
                placement
            },
        )
        .with_context(|| format!("{name}: create CPU-visible buffer"))?;
        let local = (placement == Placement::Local)
            .then(|| Buffer::new(self.gpu, (2 * BYTES) as u64, Placement::Local))
            .transpose()
            .context("create device-local control buffer")?;
        let mut elapsed = Vec::new();
        for sample in 0..SAMPLES {
            let salt = (sample + 1).wrapping_mul(0xa511_a275);
            // SAFETY: the previous submit has completed before every CPU access.
            let words = unsafe { host.host_words() };
            seed(words, sample);
            let ms = self
                .submit(&host, local.as_ref(), salt)
                .with_context(|| format!("{name}: run GPU pass"))?;
            // SAFETY: the host access barrier and timeline wait completed.
            verify_words(unsafe { host.host_words() }, sample, salt)
                .with_context(|| name.to_owned())?;
            if sample != 0 {
                elapsed.push(ms);
            }
        }
        elapsed.sort_by(f64::total_cmp);
        println!(
            "oldwolf {name} | {SAMPLES} samples verified, {WORDS} words each | kernel median {:.3} ms, range {:.3}–{:.3} ms",
            (elapsed[3] + elapsed[4]) / 2.0,
            elapsed[0],
            elapsed[7],
        );
        Ok(())
    }

    fn submit(&mut self, host: &Buffer, local: Option<&Buffer>, salt: u32) -> Result<f64> {
        use vk::PipelineStageFlags2 as Stage;

        let device = &self.gpu.device;
        let cmd = self.command;
        let shader_buffer = local.unwrap_or(host);
        let bytes = BYTES as u64;
        let host_source = BufferSpan::new(host, 0, bytes)?;
        let host_destination = BufferSpan::new(host, bytes, bytes)?;
        let source = BufferSpan::new(shader_buffer, 0, bytes)?;
        let destination = BufferSpan::new(shader_buffer, bytes, bytes)?;
        let mut packets = Vec::with_capacity(6);
        packets.extend([
            Packet::HostWrite(host_source),
            Packet::HostWrite(host_destination),
        ]);
        if local.is_some() {
            packets.push(Packet::Copy {
                source: host_source,
                destination: source,
            });
        }
        packets.push(Packet::ComputeCopy {
            source,
            destination,
            salt,
        });
        if local.is_some() {
            packets.push(Packet::Copy {
                source: destination,
                destination: host_destination,
            });
        }
        packets.push(Packet::HostRead(host_destination));
        // SAFETY: buffers and queue objects stay live through the timeline wait.
        unsafe {
            device.reset_command_pool(self.pool, vk::CommandPoolResetFlags::empty())?;
            device.begin_command_buffer(
                cmd,
                &vk::CommandBufferBeginInfo::default()
                    .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT),
            )?;
            device.cmd_reset_query_pool(cmd, self.queries, 0, 2);
            // If a packet is rejected, no command buffer is submitted.
            Recording::new(device, cmd, self.layout, self.pipeline, self.queries)
                .record(&packets)?;
            device.end_command_buffer(cmd)?;
            let point = self.point.checked_add(1).context("timeline exhausted")?;
            let commands = [vk::CommandBufferSubmitInfo::default().command_buffer(cmd)];
            let signals = [vk::SemaphoreSubmitInfo::default()
                .semaphore(self.semaphore)
                .value(point)
                .stage_mask(Stage::ALL_COMMANDS)];
            let submit = vk::SubmitInfo2::default()
                .command_buffer_infos(&commands)
                .signal_semaphore_infos(&signals);
            device.queue_submit2(self.gpu.queue, &[submit], vk::Fence::null())?;
            self.point = point;

            let semaphores = [self.semaphore];
            let values = [point];
            let wait = vk::SemaphoreWaitInfo::default()
                .semaphores(&semaphores)
                .values(&values);
            if let Err(error) = device.wait_semaphores(&wait, 5_000_000_000) {
                // The pending submission may still own the host pages. Never unwind and
                // release them after a timeout or another failure to establish completion.
                eprintln!("oldwolf timeline wait failed at point {point} ({error:?})");
                std::process::exit(1);
            }
            let mut timestamps = [0u64; 2];
            device.get_query_pool_results(
                self.queries,
                0,
                &mut timestamps,
                vk::QueryResultFlags::TYPE_64,
            )?;
            let mask = u64::MAX >> (64 - self.gpu.timestamp_bits);
            let ticks = timestamps[1].wrapping_sub(timestamps[0]) & mask;
            Ok(ticks as f64 * f64::from(self.gpu.timestamp_period) / 1_000_000.0)
        }
    }
}

impl Drop for Probe<'_> {
    fn drop(&mut self) {
        // SAFETY: an initialization failure submitted nothing, and submit only returns after
        // the timeline wait. Vulkan destroy calls allow null handles.
        unsafe {
            let device = &self.gpu.device;
            device.destroy_pipeline(self.pipeline, None);
            device.destroy_pipeline_layout(self.layout, None);
            device.destroy_query_pool(self.queries, None);
            device.destroy_semaphore(self.semaphore, None);
            device.destroy_command_pool(self.pool, None);
        }
    }
}

fn pattern(word: u32, sample: u32) -> u32 {
    word.wrapping_mul(0x9e37_79b9).rotate_left(sample) ^ sample
}

/// # Safety
/// The mapping covers exactly the same storage as buffer, is writeable, and
/// remains exclusively CPU-owned except for the synchronous submission below.
pub(crate) unsafe fn verify_xmem(
    gpu: &std::sync::Arc<Gpu>,
    buffer: &Buffer,
    title: std::ptr::NonNull<u32>,
) -> Result<()> {
    let mut probe = Probe::new(gpu)?;
    let sample = 11;
    let salt = 0x238f_fb40;
    // SAFETY: the caller owns the committed title view and the graphics queue is idle.
    seed(
        unsafe { std::slice::from_raw_parts_mut(title.as_ptr(), 2 * WORDS as usize) },
        sample,
    );
    let ms = probe.submit(buffer, None, salt)?;
    // SAFETY: the command and HOST_READ barrier completed before submit returned.
    verify_words(
        unsafe { std::slice::from_raw_parts(title.as_ptr(), 2 * WORDS as usize) },
        sample,
        salt,
    )?;
    println!("oldwolf XMem remap | {WORDS} words verified | {ms:.3} ms kernel");
    Ok(())
}

fn seed(words: &mut [u32], sample: u32) {
    for (i, word) in words[..WORDS as usize].iter_mut().enumerate() {
        *word = pattern(i as u32, sample);
    }
    words[WORDS as usize..].fill(0xcafe_babe);
}

fn verify_words(words: &[u32], sample: u32, salt: u32) -> Result<()> {
    for (i, (&source, &actual)) in words[..WORDS as usize]
        .iter()
        .zip(&words[WORDS as usize..])
        .enumerate()
    {
        let want = pattern(i as u32, sample);
        ensure!(
            source == want && actual == want ^ salt,
            "sample {sample}, word {i}: source {source:#010x}, result {actual:#010x}, expected {:#010x}",
            want ^ salt,
        );
    }
    Ok(())
}
