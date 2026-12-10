//! The adapter, device and queue a backend runs on.

use oxfuse_core::Error;
use std::collections::HashMap;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};
use std::time::Duration;

/// How long to wait for the device before a run or download fails.
pub(crate) const POLL_TIMEOUT: Duration = Duration::from_secs(30);

/// Locks `mutex` even if a thread panicked while holding it. Every value
/// guarded in this crate (a list, an `Option`, reusable buffers) is rewritten
/// or only appended to, so it is consistent after a panic, and a panic inside
/// a wgpu callback is the worst place to add another one.
pub(crate) fn lock<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(PoisonError::into_inner)
}

/// Microsoft's software renderer, as Windows ships it, can end the process with
/// an access violation when threads drive it at the same time: its shader
/// converter keeps process-wide state, and its executor races on submit. Making
/// devices, compiling pipelines, submitting and waiting one thread at a time
/// stopped that in testing.
static SOFTWARE_DX12: Mutex<()> = Mutex::new(());

/// Whether an adapter is that renderer. Real GPUs take no lock.
fn needs_serial(backend: wgpu::Backend, device_type: wgpu::DeviceType) -> bool {
    backend == wgpu::Backend::Dx12 && device_type == wgpu::DeviceType::Cpu
}

/// The longest wait a context accepts. `Duration::MAX` is the natural way to say
/// "no timeout", but a deadline is `Instant::now() + timeout`, which panics on
/// overflow, so anything longer is treated as one year.
pub(crate) const MAX_TIMEOUT: Duration = Duration::from_secs(365 * 24 * 60 * 60);

fn clamp_timeout(timeout: Duration) -> Duration {
    timeout.min(MAX_TIMEOUT)
}

/// Which limits the device is created with. `Downlevel` asks for the smallest
/// limits every supported device guarantees, so a test run proves the kernels
/// fit weaker devices than the one in the machine.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LimitsProfile {
    Adapter,
    Downlevel,
    /// The downlevel limits with the dispatch limit lowered to the given number
    /// of workgroups per dimension, so tests can force small shapes onto a folded
    /// grid with spare workgroups.
    Capped(u32),
}

pub struct Context {
    /// Set once by the device-lost callback and never cleared: every later call
    /// fails with this message instead of reaching a dead device.
    lost: Arc<Mutex<Option<String>>>,
    timeout: Duration,
    device: wgpu::Device,
    queue: wgpu::Queue,
    info: wgpu::AdapterInfo,
    /// Submit and wait under `SOFTWARE_DX12`.
    serial: bool,
    limits: wgpu::Limits,
    errors: Arc<Mutex<Vec<String>>>,
    /// Compiled pipelines by shader source. The source is a function of the
    /// kernel and its configuration only (shapes travel in a uniform buffer),
    /// so executables on this device share a pipeline instead of compiling the
    /// same shader again.
    pipelines: Mutex<HashMap<String, wgpu::ComputePipeline>>,
    /// How many shaders this device has compiled, for tests.
    compiled: AtomicUsize,
}

/// What is asked of the adapter: the faster one when a machine has several.
fn adapter_options() -> wgpu::RequestAdapterOptions<'static, 'static> {
    wgpu::RequestAdapterOptions {
        power_preference: wgpu::PowerPreference::HighPerformance,
        ..Default::default()
    }
}

impl Context {
    /// Fails with `Error::Backend` when no adapter exists. There is no CPU fallback.
    pub fn new(profile: LimitsProfile) -> Result<Self, Error> {
        Self::from_instance(&wgpu::Instance::default(), profile)
    }

    pub fn from_instance(instance: &wgpu::Instance, profile: LimitsProfile) -> Result<Self, Error> {
        let adapter = pollster::block_on(instance.request_adapter(&adapter_options()))
            .map_err(|e| Error::Backend(format!("no adapter found: {e}")))?;
        let limits = match profile {
            LimitsProfile::Adapter => adapter.limits(),
            LimitsProfile::Downlevel => wgpu::Limits::downlevel_defaults(),
            LimitsProfile::Capped(cap) => wgpu::Limits {
                max_compute_workgroups_per_dimension: cap,
                ..wgpu::Limits::downlevel_defaults()
            },
        };
        // wgpu compiles a small compute pipeline of its own when it makes a device.
        let adapter_info = adapter.get_info();
        let _one = needs_serial(adapter_info.backend, adapter_info.device_type)
            .then(|| lock(&SOFTWARE_DX12));
        let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
            required_limits: limits.clone(),
            ..Default::default()
        }))
        .map_err(|e| Error::Backend(format!("cannot create a device: {e}")))?;
        // wgpu panics on a validation error unless a handler is installed. Collect
        // them (and device loss) so a run returns `Error::Backend` instead.
        let errors = Arc::new(Mutex::new(Vec::new()));
        let sink = Arc::clone(&errors);
        device.on_uncaptured_error(Arc::new(move |e: wgpu::Error| {
            lock(&sink).push(e.to_string());
        }));
        let lost = Arc::new(Mutex::new(None));
        let state = Arc::clone(&lost);
        device.set_device_lost_callback(move |reason, message| {
            *lock(&state) = Some(format!("device lost ({reason:?}): {message}"));
        });
        drop(_one);
        let info = adapter_info;
        Ok(Context {
            serial: needs_serial(info.backend, info.device_type),
            lost,
            timeout: POLL_TIMEOUT,
            device,
            queue,
            info,
            limits,
            errors,
            pipelines: Mutex::new(HashMap::new()),
            compiled: AtomicUsize::new(0),
        })
    }

    /// The process-wide lock, for a context that needs one. Callbacks that run
    /// inside `poll` must not take it.
    fn serialized(&self) -> Option<MutexGuard<'static, ()>> {
        self.serial.then(|| lock(&SOFTWARE_DX12))
    }

    /// Every submit of this crate goes through here.
    pub(crate) fn submit(&self, commands: wgpu::CommandBuffer) -> Option<wgpu::SubmissionIndex> {
        let _one = self.serialized();
        self.queue.submit([commands])
    }

    /// Every poll of this crate goes through here.
    pub(crate) fn poll(&self, kind: wgpu::PollType) -> Result<wgpu::PollStatus, wgpu::PollError> {
        let _one = self.serialized();
        self.device.poll(kind)
    }

    /// Replaces the default 30 second wait for the device in `wait_idle` and
    /// downloads. A slow software adapter or a very large matmul can need longer.
    /// A timeout above one year (for example `Duration::MAX`) counts as one year.
    pub fn with_timeout(mut self, timeout: Duration) -> Self {
        self.timeout = clamp_timeout(timeout);
        self
    }

    pub fn timeout(&self) -> Duration {
        self.timeout
    }

    /// Fails with the device-lost message if the device is gone.
    pub fn ensure_alive(&self) -> Result<(), Error> {
        match &*lock(&self.lost) {
            Some(message) => Err(Error::Backend(message.clone())),
            None => Ok(()),
        }
    }

    /// Runs `f` with this thread's validation and out-of-memory errors captured
    /// by error scopes, so a failure is reported to the call that caused it and
    /// not to whichever call drains the shared error list next. Fails first if
    /// the device is already lost.
    pub(crate) fn scoped<T>(&self, f: impl FnOnce() -> Result<T, Error>) -> Result<T, Error> {
        self.ensure_alive()?;
        let validation = self.device.push_error_scope(wgpu::ErrorFilter::Validation);
        let memory = self.device.push_error_scope(wgpu::ErrorFilter::OutOfMemory);
        let result = f();
        let memory_error = pollster::block_on(memory.pop());
        let validation_error = pollster::block_on(validation.pop());
        let scope_error = memory_error.or(validation_error).map(|e| e.to_string());
        // A device error captured by a scope is the root cause of a follow-on
        // backend failure of the closure, so it comes first. A typed error
        // (a wrong input shape, say) keeps its meaning.
        let outcome = match (result, scope_error) {
            (Ok(value), None) => Ok(value),
            (Ok(_), Some(cause)) => Err(Error::Backend(cause)),
            (Err(Error::Backend(follow_on)), Some(cause)) => {
                Err(Error::Backend(format!("{cause} (then: {follow_on})")))
            }
            (Err(e), _) => Err(e),
        };
        match outcome {
            Ok(value) => {
                self.ensure_alive()?;
                Ok(value)
            }
            // A lost device shows up first as some other failure; the loss is
            // reported by the device-lost callback, which runs while polling.
            Err(e) => {
                let _ = self.poll(wgpu::PollType::Poll);
                Err(self.ensure_alive().err().unwrap_or(e))
            }
        }
    }

    /// A buffer of `size` bytes filled by `fill` while it is mapped at creation.
    /// Unlike `create_buffer_init` this reports a lost device as an error and
    /// does not copy the data through a temporary vector.
    pub(crate) fn buffer_init(
        &self,
        size: u64,
        usage: wgpu::BufferUsages,
        fill: impl FnOnce(&mut wgpu::BufferViewMut),
    ) -> Result<wgpu::Buffer, Error> {
        let buffer = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size,
            usage,
            mapped_at_creation: true,
        });
        {
            let mut view = buffer
                .slice(..)
                .get_mapped_range_mut()
                .map_err(|e| Error::Backend(format!("filling a buffer failed: {e}")))?;
            fill(&mut view);
        }
        buffer.unmap();
        Ok(buffer)
    }

    /// A buffer holding `data` as little-endian `f32`, written in chunks so no
    /// second copy of the tensor is built.
    pub(crate) fn buffer_from_f32(
        &self,
        data: &[f32],
        usage: wgpu::BufferUsages,
    ) -> Result<wgpu::Buffer, Error> {
        const CHUNK: usize = 16_384;
        self.buffer_init(data.len() as u64 * 4, usage, |view| {
            let mut bytes = [0u8; CHUNK * 4];
            for (index, chunk) in data.chunks(CHUNK).enumerate() {
                for (dst, v) in bytes.as_chunks_mut::<4>().0.iter_mut().zip(chunk) {
                    *dst = v.to_le_bytes();
                }
                let start = index * CHUNK * 4;
                view.slice(start..start + chunk.len() * 4)
                    .copy_from_slice(&bytes[..chunk.len() * 4]);
            }
        })
    }

    /// Number of shaders compiled on this device so far.
    #[cfg(test)]
    pub(crate) fn compiled_count(&self) -> usize {
        self.compiled.load(Ordering::Relaxed)
    }

    /// Runs `f` in `scoped` and, when it fails, drops from the cache the
    /// pipelines `f` compiled (it lists their sources in the vector it is
    /// given): an invalid pipeline must not be handed out again. Another thread
    /// that asks for the same source between the failing compile and the
    /// eviction gets the invalid pipeline once and fails once; it does not stay.
    pub(crate) fn compile_scoped<T>(
        &self,
        f: impl FnOnce(&mut Vec<String>) -> Result<T, Error>,
    ) -> Result<T, Error> {
        let mut made = Vec::new();
        let result = self.scoped(|| f(&mut made));
        if result.is_err() {
            let mut pipelines = lock(&self.pipelines);
            for source in &made {
                pipelines.remove(source);
            }
        }
        result
    }

    /// The compute pipeline for `source`, compiled on first use. A source
    /// compiled by this call is added to `made`.
    pub(crate) fn pipeline(&self, source: String, made: &mut Vec<String>) -> wgpu::ComputePipeline {
        let mut pipelines = lock(&self.pipelines);
        if let Some(pipeline) = pipelines.get(&source) {
            return pipeline.clone();
        }
        let _one = self.serialized();
        made.push(source.clone());
        self.compiled.fetch_add(1, Ordering::Relaxed);
        let module = self
            .device
            .create_shader_module(wgpu::ShaderModuleDescriptor {
                label: None,
                source: wgpu::ShaderSource::Wgsl(source.as_str().into()),
            });
        let pipeline = self
            .device
            .create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: None,
                layout: None,
                module: &module,
                entry_point: Some("main"),
                compilation_options: Default::default(),
                cache: None,
            });
        pipelines.insert(source, pipeline.clone());
        pipeline
    }

    pub fn device(&self) -> &wgpu::Device {
        &self.device
    }

    pub fn queue(&self) -> &wgpu::Queue {
        &self.queue
    }

    pub fn info(&self) -> &wgpu::AdapterInfo {
        &self.info
    }

    pub fn limits(&self) -> &wgpu::Limits {
        &self.limits
    }

    /// Blocks until all submitted work has finished, or fails after the poll timeout.
    pub fn wait_idle(&self) -> Result<(), Error> {
        self.ensure_alive()?;
        let polled = self
            .poll(wgpu::PollType::Wait {
                submission_index: None,
                timeout: Some(self.timeout),
            })
            .map(|_| ())
            .map_err(|e| e.to_string());
        self.finish_wait(polled)
    }

    /// What a wait reports once its poll returned. A device loss comes first:
    /// the device-lost callback runs while polling, so it can only be seen now,
    /// and it explains a failed poll better than the poll's own message. Then
    /// the poll's failure, then the errors collected in the meantime.
    fn finish_wait(&self, polled: Result<(), String>) -> Result<(), Error> {
        self.ensure_alive()?;
        polled.map_err(|e| Error::Backend(format!("waiting for the device failed: {e}")))?;
        match self.take_errors() {
            Some(message) => Err(Error::Backend(message)),
            None => Ok(()),
        }
    }

    #[cfg(test)]
    pub(crate) fn record_error(&self, message: &str) {
        lock(&self.errors).push(message.to_owned());
    }

    /// Drains the device errors reported since the last call.
    pub fn take_errors(&self) -> Option<String> {
        let mut errors = lock(&self.errors);
        if errors.is_empty() {
            return None;
        }
        Some(std::mem::take(&mut *errors).join("; "))
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn a_timeout_above_a_year_counts_as_a_year() {
        assert_eq!(MAX_TIMEOUT, Duration::from_secs(31_536_000));
        assert_eq!(clamp_timeout(Duration::MAX), MAX_TIMEOUT);
        assert_eq!(
            clamp_timeout(MAX_TIMEOUT + Duration::from_secs(1)),
            MAX_TIMEOUT
        );
        assert_eq!(clamp_timeout(MAX_TIMEOUT), MAX_TIMEOUT);
        assert_eq!(
            clamp_timeout(Duration::from_secs(30)),
            Duration::from_secs(30)
        );
        assert_eq!(clamp_timeout(Duration::ZERO), Duration::ZERO);
        // The clamped value is safe to add to a clock.
        assert!(std::time::Instant::now().checked_add(MAX_TIMEOUT).is_some());
    }

    #[test]
    fn a_wait_reports_a_loss_before_the_poll_failure_before_collected_errors() {
        let Ok(ctx) = Context::new(LimitsProfile::Adapter) else {
            return; // no adapter on this machine
        };
        // Nothing wrong: fine.
        assert!(ctx.finish_wait(Ok(())).is_ok());
        // A failed poll with a healthy device is reported as the poll's failure.
        let e = ctx
            .finish_wait(Err("timed out".into()))
            .unwrap_err()
            .to_string();
        assert!(
            e.contains("waiting for the device failed: timed out"),
            "{e}"
        );
        // An error collected while waiting is reported once.
        ctx.record_error("collected");
        assert!(
            ctx.finish_wait(Ok(()))
                .unwrap_err()
                .to_string()
                .contains("collected")
        );
        assert!(ctx.finish_wait(Ok(())).is_ok());
        // A device lost during the poll wins over a successful or failed poll.
        *lock(&ctx.lost) = Some("device lost (test): gone".into());
        for polled in [Ok(()), Err("poll broke".into())] {
            let e = ctx.finish_wait(polled).unwrap_err().to_string();
            assert!(e.contains("device lost (test): gone"), "{e}");
            assert!(!e.contains("waiting for the device failed"), "{e}");
        }
    }

    #[test]
    fn only_the_software_dx12_adapter_is_serialized() {
        use wgpu::{Backend, DeviceType};
        assert!(super::needs_serial(Backend::Dx12, DeviceType::Cpu));
        assert!(!super::needs_serial(Backend::Dx12, DeviceType::DiscreteGpu));
        assert!(!super::needs_serial(Backend::Vulkan, DeviceType::Cpu));
    }

    #[test]
    fn a_serialized_context_holds_the_process_lock_and_still_waits() {
        let Ok(mut context) = Context::new(LimitsProfile::Adapter) else {
            return; // no adapter on this machine
        };
        context.serial = true;
        let held = context.serialized();
        assert!(held.is_some());
        assert!(SOFTWARE_DX12.try_lock().is_err());
        drop(held);
        assert_eq!(context.wait_idle(), Ok(()));
        context.serial = false;
        assert!(context.serialized().is_none());
    }

    #[test]
    fn the_adapter_request_prefers_the_faster_device() {
        assert_eq!(
            super::adapter_options().power_preference,
            wgpu::PowerPreference::HighPerformance
        );
    }

    use super::*;

    #[test]
    fn no_adapter_is_an_error_not_a_fallback() {
        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor {
            backends: wgpu::Backends::empty(),
            ..wgpu::InstanceDescriptor::new_without_display_handle()
        });
        match Context::from_instance(&instance, LimitsProfile::Adapter) {
            Err(Error::Backend(message)) => assert!(message.contains("no adapter"), "{message}"),
            Err(other) => panic!("wrong error: {other}"),
            Ok(_) => panic!("a context without any backend must not exist"),
        }
    }

    #[test]
    fn a_device_validation_error_is_collected_not_panicked() {
        let Ok(context) = Context::new(LimitsProfile::Adapter) else {
            return; // no adapter on this machine
        };
        assert_eq!(context.take_errors(), None);
        let _ = context
            .device()
            .create_shader_module(wgpu::ShaderModuleDescriptor {
                label: None,
                source: wgpu::ShaderSource::Wgsl("this is not wgsl".into()),
            });
        let message = context
            .take_errors()
            .expect("the invalid shader was reported");
        assert!(!message.is_empty());
        assert_eq!(context.take_errors(), None, "errors are drained once read");
    }

    #[test]
    fn the_device_has_exactly_the_limits_the_profile_asked_for() {
        for profile in [LimitsProfile::Adapter, LimitsProfile::Downlevel] {
            let Ok(context) = Context::new(profile) else {
                return; // no adapter on this machine
            };
            assert_eq!(context.device().limits(), *context.limits(), "{profile:?}");
        }
    }

    #[test]
    fn wait_idle_reports_a_recorded_device_error_once() {
        let Ok(context) = Context::new(LimitsProfile::Adapter) else {
            return; // no adapter on this machine
        };
        assert_eq!(context.wait_idle(), Ok(()));
        context.record_error("injected failure");
        match context.wait_idle() {
            Err(Error::Backend(m)) => assert!(m.contains("injected failure"), "{m}"),
            other => panic!("the recorded error must surface, got {other:?}"),
        }
        assert_eq!(
            context.wait_idle(),
            Ok(()),
            "errors are drained once reported"
        );
    }

    #[test]
    fn the_downlevel_profile_requests_no_more_than_the_downlevel_limits() {
        let Ok(context) = Context::new(LimitsProfile::Downlevel) else {
            return; // no adapter on this machine
        };
        let floor = wgpu::Limits::downlevel_defaults();
        assert_eq!(
            context.limits().max_compute_workgroups_per_dimension,
            floor.max_compute_workgroups_per_dimension
        );
        assert_eq!(
            context.limits().max_storage_buffer_binding_size,
            floor.max_storage_buffer_binding_size
        );
    }
    /// Poisons `mutex` the way a panic inside a callback would.
    fn poison<T: Send>(mutex: &Mutex<T>) {
        std::thread::scope(|scope| {
            let panicked = scope
                .spawn(|| {
                    let _held = mutex.lock().unwrap();
                    panic!("poisoned on purpose");
                })
                .join();
            assert!(panicked.is_err());
        });
        assert!(mutex.is_poisoned());
    }

    const EMPTY_SHADER: &str = "@compute @workgroup_size(1) fn main() {}";

    /// Creates a buffer with no usage: a validation error.
    fn provoke_validation_error(context: &Context) {
        let _invalid = context.device().create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size: 16,
            usage: wgpu::BufferUsages::empty(),
            mapped_at_creation: false,
        });
    }

    #[test]
    fn lock_hands_out_the_data_of_a_poisoned_mutex() {
        let mutex = Mutex::new(vec![1, 2]);
        poison(&mutex);
        lock(&mutex).push(3);
        assert_eq!(*lock(&mutex), vec![1, 2, 3]);
    }

    #[test]
    fn a_poisoned_lost_state_still_reports_a_loss_and_health() {
        let Ok(context) = Context::new(LimitsProfile::Adapter) else {
            return; // no adapter on this machine
        };
        poison(&context.lost);
        assert_eq!(context.ensure_alive(), Ok(()));
        *lock(&context.lost) = Some("device lost (test): gone".into());
        assert!(
            context
                .ensure_alive()
                .unwrap_err()
                .to_string()
                .contains("gone")
        );
    }

    #[test]
    fn poisoned_error_list_still_collects_and_drains() {
        let Ok(context) = Context::new(LimitsProfile::Adapter) else {
            return; // no adapter on this machine
        };
        poison(&context.errors);
        context.record_error("kept");
        // The device-error callback appends through the same lock.
        provoke_validation_error(&context);
        let _ = context.device().poll(wgpu::PollType::Poll);
        let message = context.take_errors().expect("both errors are kept");
        assert!(message.contains("kept"), "{message}");
        assert!(
            message.contains("; "),
            "the callback's error is kept too: {message}"
        );
        assert_eq!(context.take_errors(), None);
    }

    #[test]
    fn a_poisoned_pipeline_cache_still_compiles_and_shares() {
        let Ok(context) = Context::new(LimitsProfile::Adapter) else {
            return; // no adapter on this machine
        };
        poison(&context.pipelines);
        let mut made = Vec::new();
        context.pipeline(EMPTY_SHADER.into(), &mut made);
        context.pipeline(EMPTY_SHADER.into(), &mut made);
        assert_eq!(context.compiled_count(), 1);
        assert_eq!(made, vec![EMPTY_SHADER.to_string()]);
    }

    #[test]
    fn a_failed_compile_leaves_nothing_in_the_cache_and_a_good_one_stays() {
        let Ok(context) = Context::new(LimitsProfile::Adapter) else {
            return; // no adapter on this machine
        };
        let bad = "this is not wgsl";
        let failed = context.compile_scoped(|made| {
            context.pipeline(EMPTY_SHADER.into(), made);
            context.pipeline(bad.into(), made);
            Ok(())
        });
        assert!(matches!(failed, Err(Error::Backend(_))), "{failed:?}");
        assert_eq!(context.compiled_count(), 2);
        // Both sources of the failed call were compiled by it, so both are
        // gone and compile again.
        let mut made = Vec::new();
        context.pipeline(EMPTY_SHADER.into(), &mut made);
        assert_eq!(context.compiled_count(), 3);
        assert_eq!(made, vec![EMPTY_SHADER.to_string()]);
        // A successful call keeps what it compiled.
        let ok = context.compile_scoped(|made| {
            context.pipeline(EMPTY_SHADER.into(), made);
            Ok(())
        });
        assert_eq!(ok, Ok(()));
        assert_eq!(context.compiled_count(), 3, "a cache hit compiles nothing");
    }

    #[test]
    fn a_source_another_call_compiled_is_not_evicted_by_a_failing_call() {
        let Ok(context) = Context::new(LimitsProfile::Adapter) else {
            return; // no adapter on this machine
        };
        let mut earlier = Vec::new();
        context.pipeline(EMPTY_SHADER.into(), &mut earlier);
        let failed: Result<(), Error> = context.compile_scoped(|made| {
            // A cache hit: this call did not compile it.
            context.pipeline(EMPTY_SHADER.into(), made);
            Err(Error::Backend("later failure".into()))
        });
        assert_eq!(failed, Err(Error::Backend("later failure".into())));
        let mut again = Vec::new();
        context.pipeline(EMPTY_SHADER.into(), &mut again);
        assert!(again.is_empty(), "still cached");
        assert_eq!(context.compiled_count(), 1);
    }

    #[test]
    fn a_scope_error_is_the_root_cause_of_a_backend_follow_on() {
        let Ok(context) = Context::new(LimitsProfile::Adapter) else {
            return; // no adapter on this machine
        };
        // The closure succeeds but a device error happened inside it.
        let hidden = context.scoped(|| {
            provoke_validation_error(&context);
            Ok(())
        });
        assert!(matches!(hidden, Err(Error::Backend(_))), "{hidden:?}");
        // The closure then fails with a backend error of its own: the device
        // error comes first and the follow-on is kept as context.
        let Err(Error::Backend(message)) = context.scoped(|| {
            provoke_validation_error(&context);
            Err::<(), _>(Error::Backend("follow-on".into()))
        }) else {
            panic!("a backend error is expected");
        };
        assert!(message.ends_with("(then: follow-on)"), "{message}");
        assert!(message.len() > "(then: follow-on)".len(), "{message}");
    }

    #[test]
    fn a_typed_error_is_never_replaced_by_a_scope_error() {
        let Ok(context) = Context::new(LimitsProfile::Adapter) else {
            return; // no adapter on this machine
        };
        let typed = Error::InputCount {
            expected: 1,
            found: 2,
        };
        let got = context.scoped(|| {
            provoke_validation_error(&context);
            Err::<(), _>(typed.clone())
        });
        assert_eq!(got, Err(typed));
        // Without a scope error a backend error passes through unchanged.
        let plain = context.scoped(|| Err::<(), _>(Error::Backend("plain".into())));
        assert_eq!(plain, Err(Error::Backend("plain".into())));
    }
}
