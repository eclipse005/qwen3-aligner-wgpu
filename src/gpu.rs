//! Device / queue wrapper and buffer plumbing.
//!
//! Two conventions, enforced by the constructors below:
//!
//! * storage buffers are always allocated 16-byte padded, so a `array<vec4<u32>>`
//!   view over an f16 payload never runs off the end;
//! * activation tensors are f16, indexed as two halves per `u32`.

use anyhow::{bail, Context, Result};

/// A wgpu device plus the queue, adapter info and negotiated limits.
pub struct Gpu {
    pub device: wgpu::Device,
    pub queue: wgpu::Queue,
    pub info: wgpu::AdapterInfo,
    pub limits: wgpu::Limits,
    pub features: wgpu::Features,
    /// Compiled-pipeline cache (see [`pipeline_cache_path`]).  `None` when the
    /// adapter does not offer the feature.
    pub pipeline_cache: Option<wgpu::PipelineCache>,
    /// Where that cache is persisted, if it is.
    pub pipeline_cache_path: Option<std::path::PathBuf>,
}

/// Which device to run on.
///
/// The choice is explicit and enumerable rather than "whatever wgpu hands back":
/// a caller can run on the integrated GPU while the discrete one is busy, pin a
/// backend, or address the same machine's adapters by index.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub enum DeviceSelector {
    /// The default: discrete, then integrated, then a virtual GPU. CPU adapters
    /// are skipped. Native backends are probed first (Metal before Vulkan on
    /// Apple platforms, Vulkan before Metal elsewhere), D3D12 only when they
    /// expose no real GPU, GL last (see [`backend_plan`]).
    #[default]
    Auto,
    /// A compute runtime and which device of it: `Runtime { api: Vulkan, index: 1 }`
    /// for `vulkan:1`.  This is the axis users mean by "backend".
    ///
    /// The vendor is *not* part of the choice: an NVIDIA card can be driven
    /// through Vulkan or D3D12, and those are different code paths.
    Runtime { api: wgpu::Backend, index: usize },
    /// The host implementation: the CPU audio tower plus
    /// [`crate::cpu_decoder::CpuTextDecoder`].  Needs no adapter at all.
    /// Falling back when no GPU can be opened is [`Backend::Auto`]'s policy,
    /// not something this selector does by itself.
    Cpu,
    /// Debug/addressing view: index into [`list_devices`] (one entry per
    /// *(device, runtime)* pair) — for disambiguating what the listing printed.
    Index(usize),
    /// Last resort: a case-insensitive substring of the adapter name.
    Name(String),
}

/// The compute runtimes this engine can run on, as `--device` spells them.
///
/// `cpu` is our own implementation (see [`DeviceSelector::Cpu`]).  On Windows
/// wgpu drives the GPU through D3D12 **compute**, not DirectML.
pub const RUNTIMES: &[(&str, wgpu::Backend)] = &[
    ("vulkan", wgpu::Backend::Vulkan),
    ("metal", wgpu::Backend::Metal),
    ("dx12", wgpu::Backend::Dx12),
    ("d3d12", wgpu::Backend::Dx12),
    ("gl", wgpu::Backend::Gl),
    ("webgpu", wgpu::Backend::BrowserWebGpu),
];

impl DeviceSelector {
    /// Parse a CLI-style spec.
    ///
    /// * `auto` — the best adapter ([`Backend::Auto`] is what may fall back)
    /// * `cpu` — the CPU implementation
    /// * `<runtime>[:<index>]` — `vulkan`, `vulkan:1`, `dx12`, `metal:0`, `gl`
    /// * `#<n>` / `<n>` — raw index into [`list_devices`]
    /// * anything else — substring of the adapter name
    ///
    /// `gpu` is rejected here. It is a [`Backend`], not an adapter name.
    pub fn parse(spec: &str) -> Result<Self> {
        let s = spec.trim();
        if s.is_empty() || s.eq_ignore_ascii_case("auto") {
            return Ok(Self::Auto);
        }
        if s.eq_ignore_ascii_case("cpu") {
            return Ok(Self::Cpu);
        }
        if s.eq_ignore_ascii_case("gpu") {
            bail!("`gpu` is a backend, not an adapter name — use Backend::Gpu or `--device gpu`");
        }
        if let Some(rest) = s.strip_prefix('#') {
            return Ok(Self::Index(rest.trim().parse().context("device index")?));
        }
        if let Ok(i) = s.parse::<usize>() {
            return Ok(Self::Index(i));
        }
        // `<runtime>[:<index>]`
        let (name, index) = match s.split_once(':') {
            Some((n, i)) => (n, i.trim().parse().context("runtime device index")?),
            None => (s, 0usize),
        };
        if let Some((_, api)) = RUNTIMES.iter().find(|(n, _)| name.eq_ignore_ascii_case(n)) {
            return Ok(Self::Runtime { api: *api, index });
        }
        Ok(Self::Name(s.to_lowercase()))
    }

    fn matches(&self, info: &wgpu::AdapterInfo) -> bool {
        match self {
            Self::Auto => true,
            Self::Name(n) => info.name.to_lowercase().contains(n),
            Self::Index(_) | Self::Cpu => true,
            Self::Runtime { api, .. } => info.backend == *api,
        }
    }
}

/// Which tower to run, separate from which adapter [`DeviceSelector`] names.
///
/// * [`Self::Auto`] — a real GPU, or the CPU towers when none can be opened.
///   An unpinned selector tries discrete, then integrated, then a virtual GPU.
/// * [`Self::Cpu`] — the CPU towers. No adapter.
/// * [`Self::Gpu`] — that adapter, or an error. [`DeviceSelector::Auto`] walks
///   discrete then integrated and does not fall back to the host.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Backend {
    Auto,
    Cpu,
    Gpu(DeviceSelector),
}

impl Backend {
    /// `auto` / `cpu` / `gpu`, or anything [`DeviceSelector::parse`] accepts
    /// wrapped as [`Self::Gpu`] (`vulkan:0`, `#1`, an adapter substring).
    pub fn parse(spec: &str) -> Result<Self> {
        let s = spec.trim();
        if s.is_empty() || s.eq_ignore_ascii_case("auto") {
            return Ok(Self::Auto);
        }
        if s.eq_ignore_ascii_case("cpu") {
            return Ok(Self::Cpu);
        }
        if s.eq_ignore_ascii_case("gpu") {
            return Ok(Self::Gpu(DeviceSelector::Auto));
        }
        Ok(Self::Gpu(DeviceSelector::parse(s)?))
    }

    /// `Cpu` and `Auto` keep their policies. Any other selector is a required GPU.
    pub fn from_selector(selector: DeviceSelector) -> Self {
        match selector {
            DeviceSelector::Cpu => Self::Cpu,
            DeviceSelector::Auto => Self::Auto,
            other => Self::Gpu(other),
        }
    }
}

/// The native compute backends of this OS, best first.
///
/// `Gl` is deliberately absent.  On Windows the GL backend is WGL: creating its
/// `Instance` starts a hidden-window helper thread and loads `opengl32.dll` plus
/// the vendor's *OpenGL* ICD (Intel's `igxelpgicd64.dll`, for example), even
/// when nothing ever drives it.  An unused GL instance outlives the probe (the
/// device keeps the whole `wgpu_core::Global`, and with it every initialized
/// backend, alive for the process), and that OpenGL ICD then faults while
/// unloading itself inside `LdrShutdownProcess`.  GL is still offered, one tier
/// down.
fn primary_backends() -> &'static [wgpu::Backend] {
    if cfg!(any(target_os = "macos", target_os = "ios")) {
        // Metal is the OS compute API there; Vulkan needs a portability layer.
        &[wgpu::Backend::Metal, wgpu::Backend::Vulkan]
    } else {
        &[wgpu::Backend::Vulkan, wgpu::Backend::Metal]
    }
}

/// The compatibility tier: the OS's second-choice compute API, probed only when
/// the native tier exposes no real GPU.
///
/// wgpu's default features compile D3D12 on every platform, but only Windows has
/// devices for it — elsewhere the tier is empty and costs nothing.
fn compat_backends() -> &'static [wgpu::Backend] {
    if cfg!(target_os = "windows") {
        &[wgpu::Backend::Dx12]
    } else {
        &[]
    }
}

/// The last-resort tier, probed only when no higher tier exposes a real GPU.
fn fallback_backends() -> &'static [wgpu::Backend] {
    &[wgpu::Backend::Gl]
}

/// One probing tier: the backends to try, in this order, each in its own
/// single-backend `wgpu::Instance`.
#[derive(Debug, PartialEq, Eq)]
struct BackendTier {
    backends: Vec<wgpu::Backend>,
}

/// Which backends to initialize for `selector`, best tier first.
///
/// An explicit `DeviceSelector::Runtime` pins the plan to that one backend and
/// nothing else is ever initialized.  Everything else (`auto`, `cpu`, a raw
/// index, a name substring) is unpinned: the OS's native compute backends first,
/// the compatibility API next, `Gl` last.  Pure, so the tiering is testable
/// without a GPU.
fn backend_plan(selector: Option<&DeviceSelector>) -> Vec<BackendTier> {
    if let Some(DeviceSelector::Runtime { api, .. }) = selector {
        return vec![BackendTier {
            backends: vec![*api],
        }];
    }
    [primary_backends(), compat_backends(), fallback_backends()]
        .into_iter()
        .filter(|backends| !backends.is_empty())
        .map(|backends| BackendTier {
            backends: backends.to_vec(),
        })
        .collect()
}

/// Order graphics APIs the way [`backend_plan`] probes them: Metal first on
/// macOS/iOS, Vulkan first everywhere else, D3D12 next, GL last.
fn api_rank(backend: wgpu::Backend) -> u8 {
    let apple = cfg!(any(target_os = "macos", target_os = "ios"));
    match backend {
        wgpu::Backend::Vulkan => u8::from(apple),
        wgpu::Backend::Metal => u8::from(!apple),
        wgpu::Backend::Dx12 => 2,
        wgpu::Backend::Gl => 3,
        _ => 4,
    }
}

/// Enumerate one backend's adapters, in an `Instance` that initializes that
/// backend and no other.
///
/// The instance is returned with its adapters because it has to outlive them
/// (`Adapter` needs the driver context it was enumerated from).  Handing it back
/// instead of keeping it in a long-lived struct is what lets a losing backend be
/// torn down before the next one is initialized.
fn probe_backend(backend: wgpu::Backend) -> (wgpu::Instance, Vec<wgpu::Adapter>) {
    let mut desc = wgpu::InstanceDescriptor::new_without_display_handle();
    desc.backends = wgpu::Backends::from(backend);
    let backends = desc.backends;
    let instance = wgpu::Instance::new(desc);
    let adapters = pollster::block_on(instance.enumerate_adapters(backends));
    (instance, adapters)
}

/// Walk `plan` until a real GPU turns up, and return that backend's adapters.
///
/// Every backend gets its own `Instance`, and one that exposes nothing is
/// dropped — together with the driver it loaded — before the next backend is
/// initialized.  A tier that exposes only software adapters does not stop the
/// walk, because a lower tier may still hold the real GPU; when no tier has one,
/// the first tier that exposed anything is returned, so a CPU-only machine can
/// still list and address what it has.  Returning the winning instance keeps it
/// alive for as long as the adapters made from it.
fn probe_plan(plan: &[BackendTier]) -> Option<(wgpu::Instance, Vec<wgpu::Adapter>)> {
    let mut software: Option<(wgpu::Instance, Vec<wgpu::Adapter>)> = None;
    for tier in plan {
        for &backend in &tier.backends {
            let (instance, adapters) = probe_backend(backend);
            if adapters.is_empty() {
                continue;
            }
            if adapters
                .iter()
                .any(|a| is_real_gpu(a.get_info().device_type))
            {
                return Some((instance, adapters));
            }
            if software.is_none() {
                software = Some((instance, adapters));
            }
        }
    }
    software
}

/// Discrete, then integrated, then virtual. A CPU adapter is not a GPU.
/// The second key of [`rank`] is the graphics API, ordered by [`api_rank`].
fn device_class(kind: wgpu::DeviceType) -> u8 {
    match kind {
        wgpu::DeviceType::DiscreteGpu => 0,
        wgpu::DeviceType::IntegratedGpu => 1,
        wgpu::DeviceType::VirtualGpu => 2,
        wgpu::DeviceType::Cpu => 3,
        _ => 4,
    }
}

/// A real GPU for the purpose of stopping the tier walk: discrete, integrated or
/// virtual, but not a software adapter.  Integrated counts — stopping only on a
/// discrete GPU would walk an iGPU-only laptop (and every Apple Silicon Mac) on
/// into D3D12 and then WGL for nothing.
fn is_real_gpu(kind: wgpu::DeviceType) -> bool {
    matches!(
        kind,
        wgpu::DeviceType::DiscreteGpu
            | wgpu::DeviceType::IntegratedGpu
            | wgpu::DeviceType::VirtualGpu
    )
}

fn rank(info: &wgpu::AdapterInfo) -> (u8, u8) {
    (device_class(info.device_type), api_rank(info.backend))
}

/// `#0 NVIDIA … (Vulkan, DiscreteGpu), #1 Intel …` — for "no such device" errors.
fn list_names(adapters: &[wgpu::Adapter]) -> String {
    adapters
        .iter()
        .enumerate()
        .map(|(i, a)| {
            let info = a.get_info();
            format!(
                "#{i} {} ({:?}, {:?})",
                info.name, info.backend, info.device_type
            )
        })
        .collect::<Vec<_>>()
        .join(", ")
}

/// One enumerated adapter: what you need to choose a device, without creating
/// one.
#[derive(Debug, Clone)]
pub struct DeviceInfo {
    pub name: String,
    pub backend: wgpu::Backend,
    pub device_type: wgpu::DeviceType,
    pub driver: String,
    pub driver_info: String,
    /// `max_storage_buffer_binding_size` — the limit the tiling exists for.
    pub max_binding_bytes: u64,
    pub max_workgroup_storage: u32,
    pub subgroup: bool,
    /// The adapter's promised subgroup width range.  Kernels that fold lane xors
    /// need `32..=32`; anything else must take the shared-memory path.
    pub subgroup_min: u32,
    pub subgroup_max: u32,
    pub timestamps: bool,
    /// Whether this runtime can persist compiled pipelines (`VkPipelineCache` /
    /// `ID3D12PipelineLibrary`).
    pub pipeline_cache: bool,
    /// PCI ids — information for the listing, never a selector.
    pub vendor_id: u32,
    pub device_id: u32,
}

impl DeviceInfo {
    /// One line, same shape as [`Gpu::describe`].
    pub fn describe(&self) -> String {
        let sg = if !self.subgroup {
            "none".to_string()
        } else if self.subgroup_min == self.subgroup_max {
            self.subgroup_min.to_string()
        } else {
            format!("{}..{}", self.subgroup_min, self.subgroup_max)
        };
        format!(
            "{} ({:?}, {:?}) | {} {} | wg workgroup storage {} B, binding {} MiB, subgroup {sg}",
            self.name,
            self.backend,
            self.device_type,
            self.driver,
            self.driver_info,
            self.max_workgroup_storage,
            self.max_binding_bytes / (1024 * 1024),
        )
    }

    fn from_adapter(a: &wgpu::Adapter) -> Self {
        let i = a.get_info();
        let l = a.limits();
        let f = a.features();
        Self {
            name: i.name,
            backend: i.backend,
            device_type: i.device_type,
            driver: i.driver,
            driver_info: i.driver_info,
            max_binding_bytes: l.max_storage_buffer_binding_size,
            max_workgroup_storage: l.max_compute_workgroup_storage_size,
            subgroup: f.contains(wgpu::Features::SUBGROUP),
            subgroup_min: i.subgroup_min_size,
            subgroup_max: i.subgroup_max_size,
            timestamps: f.contains(wgpu::Features::TIMESTAMP_QUERY),
            pipeline_cache: f.contains(wgpu::Features::PIPELINE_CACHE),
            vendor_id: i.vendor,
            device_id: i.device,
        }
    }
}

/// Every adapter this engine can use, in the order [`DeviceSelector::Index`]
/// indexes into.  One entry per *(device, graphics API)* pair: the same
/// physical GPU appears once per API it is reachable through.
///
/// Probed exactly like [`Gpu::new_with`] probes for `#N`: native backends first,
/// lower tiers only when they expose no real GPU.
pub async fn list_devices() -> Vec<DeviceInfo> {
    let plan = backend_plan(None);
    let Some((_probe, adapters)) = probe_plan(&plan) else {
        return Vec::new();
    };
    adapters.iter().map(DeviceInfo::from_adapter).collect()
}

/// One selectable target, named the way [`DeviceSelector::parse`] wants it:
/// `vulkan:0`, `dx12:1`, …  The runtime is the axis; the vendor and device
/// class are information.
#[derive(Debug, Clone)]
pub struct DeviceTarget {
    /// `<runtime>:<index>`, e.g. `vulkan:1` — feed it back via `--device`.
    pub spec: String,
    pub info: DeviceInfo,
    /// True when [`DeviceSelector::Auto`] would pick this target.
    pub is_default: bool,
}

impl DeviceTarget {
    /// `vulkan:0  NVIDIA … (NVIDIA, dGPU, driver 572.75) binding 2047 MiB, subgroup 32`
    pub fn describe(&self) -> String {
        let sg = if !self.info.subgroup {
            "no subgroup".to_string()
        } else if self.info.subgroup_min == self.info.subgroup_max {
            format!("subgroup {}", self.info.subgroup_min)
        } else {
            format!(
                "subgroup {}..{}",
                self.info.subgroup_min, self.info.subgroup_max
            )
        };
        format!(
            "{}{:<10} {} ({}, {}, driver {}) binding {} MiB, {sg}, pso-cache {}",
            if self.is_default { "* " } else { "  " },
            self.spec,
            self.info.name,
            vendor_label(self.info.vendor_id),
            self.info.device_type_str(),
            self.info.driver,
            self.info.max_binding_bytes / (1024 * 1024),
            if self.info.pipeline_cache {
                "yes"
            } else {
                "no"
            },
        )
    }
}

impl DeviceInfo {
    fn device_type_str(&self) -> &'static str {
        match self.device_type {
            wgpu::DeviceType::DiscreteGpu => "dGPU",
            wgpu::DeviceType::IntegratedGpu => "iGPU",
            wgpu::DeviceType::VirtualGpu => "vGPU",
            wgpu::DeviceType::Cpu => "CPU",
            _ => "other",
        }
    }
}

fn vendor_label(id: u32) -> &'static str {
    match id {
        0x10DE => "NVIDIA",
        0x1002 | 0x1022 => "AMD",
        0x8086 => "Intel",
        0x106B => "Apple",
        0x1414 => "Microsoft",
        _ => "other",
    }
}

/// The user-facing device list: every adapter, named `<runtime>:<index>`, with
/// the runtime's devices ordered discrete-before-integrated (so the index is
/// stable), and the whole list ordered by [`rank`] with the default marked.
pub async fn list_targets() -> Vec<DeviceTarget> {
    let plan = backend_plan(None);
    let Some((_probe, adapters)) = probe_plan(&plan) else {
        return Vec::new();
    };
    let mut infos: Vec<DeviceInfo> = adapters.iter().map(DeviceInfo::from_adapter).collect();
    infos.sort_by_key(|d| (rank_of(d), d.name.clone()));

    let mut per_runtime: std::collections::HashMap<wgpu::Backend, usize> =
        std::collections::HashMap::new();
    let mut targets: Vec<DeviceTarget> = Vec::new();
    for info in infos {
        let api = info.backend;
        let n = *per_runtime.entry(api).or_insert(0);
        per_runtime.insert(api, n + 1);
        targets.push(DeviceTarget {
            spec: format!("{}:{n}", runtime_name(api)),
            info,
            is_default: false,
        });
    }
    if let Some(first) = targets.first_mut() {
        first.is_default = true;
    }
    targets
}

/// The name users type for a runtime (and what `warn`/`skip` messages say).
pub fn runtime_name(api: wgpu::Backend) -> &'static str {
    RUNTIMES
        .iter()
        .find(|(_, b)| *b == api)
        .map(|(n, _)| *n)
        .unwrap_or("other")
}

fn rank_of(d: &DeviceInfo) -> (u8, u8) {
    (device_class(d.device_type), api_rank(d.backend))
}

impl Gpu {
    /// Enumerate adapters and pick one.  `prefer` matches a case-insensitive
    /// substring of the adapter name (e.g. `"nvidia"`, `"intel"`); without it
    /// Auto tries discrete, then integrated, then a virtual GPU, and skips CPU adapters.
    ///
    /// Shorthand for [`Gpu::new_with`] with [`DeviceSelector::Name`] / `Auto`.
    pub async fn new(prefer: Option<&str>) -> Result<Self> {
        let sel = match prefer {
            Some(p) => DeviceSelector::parse(p)?,
            None => DeviceSelector::Auto,
        };
        Self::new_with(sel).await
    }

    /// The explicit form: choose a runtime (`vulkan`, `dx12`, `metal`, `gl`) and
    /// which device of it, or a raw index / name.
    ///
    /// Shorthand: `Gpu::new(Some("vulkan:1"))`.
    pub async fn new_with(selector: DeviceSelector) -> Result<Self> {
        if selector == DeviceSelector::Cpu {
            // `WgpuAsr::load_with_selector` handles `Cpu` before it gets here (it
            // never creates an adapter); this is the guard for direct callers.
            bail!(
                "DeviceSelector::Cpu is the host backend, not a wgpu device — \
                 use WgpuAsr::load_on(.., DeviceSelector::Cpu) or `transcribe --cpu-dec`"
            );
        }
        let t = std::time::Instant::now();
        // One backend per `wgpu::Instance`, and only the backends the plan
        // needs: a losing backend's instance - and the driver it loaded - is
        // dropped while probing, so the device below is the only thing that
        // keeps a backend alive.  `_probe` is that winning instance; the
        // `Device` shares its `wgpu_core::Global`, so it stays loaded for as
        // long as the device does and no further.
        let plan = backend_plan(Some(&selector));
        let Some((_probe, adapters)) = probe_plan(&plan) else {
            bail!("no wgpu adapters found (selector {selector:?}); try listing them first");
        };
        crate::load_trace::note("gpu: instance + enumerate", t);

        // `Runtime { api, index }` picks the index-th *device* of that runtime,
        // ordered best-first (discrete before integrated), so `vulkan:1` is a
        // stable name for "the second GPU Vulkan can see".  `Auto` uses that
        // same ordering across all runtimes.
        // `Auto` walks every real GPU, discrete before integrated. A named
        // adapter or a runtime index stays on that one device.
        let candidates: Vec<&wgpu::Adapter> = match &selector {
            DeviceSelector::Index(i) => vec![adapters.get(*i).ok_or_else(|| {
                anyhow::anyhow!(
                    "device #{i} does not exist ({} adapter(s) visible: {})",
                    adapters.len(),
                    list_names(&adapters)
                )
            })?],
            sel => {
                let mut hits: Vec<&wgpu::Adapter> = adapters
                    .iter()
                    .filter(|a| sel.matches(&a.get_info()))
                    .filter(|a| {
                        !matches!(sel, DeviceSelector::Auto)
                            || is_real_gpu(a.get_info().device_type)
                    })
                    .collect();
                if hits.is_empty() {
                    let hint = if matches!(sel, DeviceSelector::Auto) {
                        String::new()
                    } else {
                        format!(" matching {sel:?}")
                    };
                    bail!("no adapter{hint} (visible: {})", list_names(&adapters));
                }
                hits.sort_by_key(|a| rank(&a.get_info()));
                match sel {
                    DeviceSelector::Runtime { index, .. } => {
                        vec![hits.get(*index).copied().ok_or_else(|| {
                            anyhow::anyhow!(
                                "that runtime has {} device(s), index {index} is out of range",
                                hits.len()
                            )
                        })?]
                    }
                    DeviceSelector::Auto => hits,
                    _ => vec![hits[0]],
                }
            }
        };

        let t = std::time::Instant::now();
        let mut opened = None;
        let mut skipped: Option<anyhow::Error> = None;
        for adapter in &candidates {
            let info = adapter.get_info();
            let features = adapter.features();
            let limits = adapter.limits();
            match adapter
                .request_device(&wgpu::DeviceDescriptor {
                    label: Some("qwen3-aligner-wgpu"),
                    // Timestamp queries gate the per-op step profiler; SUBGROUP lets
                    // reductions use warp intrinsics instead of shared-memory
                    // butterflies; SHADER_F16 enables native f16 GEMM tiles.
                    // All are intersected with what the adapter reports, so an
                    // adapter without them still gets a device.
                    required_features: features
                        & (wgpu::Features::TIMESTAMP_QUERY
                            | wgpu::Features::TIMESTAMP_QUERY_INSIDE_ENCODERS
                            | wgpu::Features::TIMESTAMP_QUERY_INSIDE_PASSES
                            | wgpu::Features::SUBGROUP
                            | wgpu::Features::SHADER_F16
                            | wgpu::Features::PIPELINE_CACHE),
                    required_limits: limits.clone(),
                    ..Default::default()
                })
                .await
            {
                Ok((device, queue)) => {
                    opened = Some((info, features, limits, device, queue));
                    break;
                }
                Err(e) => {
                    if candidates.len() > 1 {
                        eprintln!(
                            "qwen-aligner: skip {} ({:?}, {:?}): {e:#}",
                            info.name, info.backend, info.device_type
                        );
                    }
                    skipped = Some(e.into());
                }
            }
        }
        crate::load_trace::note("gpu: request_device", t);
        let Some((info, features, limits, device, queue)) = opened else {
            return Err(skipped.context("request_device")?);
        };

        // surface async validation errors / device loss instead of dying later
        // at an unrelated map with a bare "async map a buffer"
        device.on_uncaptured_error(std::sync::Arc::new(|e| {
            eprintln!("[wgpu uncaptured error] {e}");
        }));

        // Persisted pipeline cache: the key includes the adapter and driver so a
        // driver update gets a fresh cache, and `fallback: true` makes a stale or
        // foreign cache a miss rather than fatal.  Only created when the adapter
        // offers the feature — `create_pipeline_cache` validates it and poisons
        // the device otherwise.
        let cache_supported = features.contains(wgpu::Features::PIPELINE_CACHE);
        let (pipeline_cache, pipeline_cache_path) = match pipeline_cache_path(&info) {
            Some(path) if cache_supported => {
                let seed = std::fs::read(&path).ok();
                // SAFETY: the blob is driver-produced opaque data.  It is read
                // from our own cache directory, keyed on the adapter and driver
                // version, and `fallback: true` makes an unreadable or foreign
                // blob a cache miss instead of a failure.
                let cache = unsafe {
                    device.create_pipeline_cache(&wgpu::PipelineCacheDescriptor {
                        label: Some("pipeline_cache"),
                        data: seed.as_deref(),
                        fallback: true,
                    })
                };
                (Some(cache), Some(path))
            }
            _ => (None, None),
        };

        Ok(Self {
            device,
            queue,
            info,
            limits,
            features,
            pipeline_cache,
            pipeline_cache_path,
        })
    }

    /// Write the compiled pipelines back to disk so the next process starts
    /// warm.  Called once, after the decoder and the audio tower have built
    /// everything they are going to build.
    pub fn save_pipeline_cache(&self) -> Result<()> {
        let (Some(cache), Some(path)) = (&self.pipeline_cache, &self.pipeline_cache_path) else {
            return Ok(());
        };
        let Some(data) = cache.get_data() else {
            return Ok(());
        };
        if let Some(dir) = path.parent() {
            std::fs::create_dir_all(dir)?;
        }
        std::fs::write(path, &data)?;
        eprintln!(
            "[pipeline cache] wrote {} KiB to {}",
            data.len() / 1024,
            path.display()
        );
        Ok(())
    }

    /// Whether the reduction kernels may use warp shuffles.
    ///
    /// Not just the feature: the shuffles fold lane xors at 16, 8, 4, 2, 1, which
    /// is a 32-lane butterfly.  An adapter that reports any other subgroup width
    /// gets the shared-memory tree instead of a wrong answer.
    pub fn subgroup32(&self) -> bool {
        self.features.contains(wgpu::Features::SUBGROUP)
            && self.info.subgroup_min_size == 32
            && self.info.subgroup_max_size == 32
    }

    /// Whether the adapter can execute native `f16` arithmetic in shaders.
    pub fn has_f16(&self) -> bool {
        self.features.contains(wgpu::Features::SHADER_F16)
    }

    /// Whether the adapter can execute WGSL `subgroup*` builtins.
    pub fn has_subgroups(&self) -> bool {
        self.features.contains(wgpu::Features::SUBGROUP)
    }

    /// Which softmax reduction this adapter should compile.
    ///
    /// Warp32 keeps the existing XOR butterfly exactly for NVIDIA/Apple, so
    /// their reduction order (and therefore the gold gate) cannot move.
    /// Other subgroup widths get the portable `subgroupAdd`/`subgroupMax`
    /// path; devices without subgroups keep the shared-memory tree.
    pub fn subgroup_mode(&self) -> crate::shaders::SubgroupMode {
        if self.subgroup32() {
            crate::shaders::SubgroupMode::Warp32
        } else if self.has_subgroups() {
            crate::shaders::SubgroupMode::Generic
        } else {
            crate::shaders::SubgroupMode::None
        }
    }

    /// Whether to build GEMMs with native `f16` shared-memory tiles.
    ///
    /// Only valid for the f16 storage format: a bf16 checkpoint must keep the
    /// existing bf16 unpacking path.  `QALIGN_F16_KERNEL` allows an A/B switch.
    pub fn use_f16_kernel(&self) -> bool {
        if crate::shaders::half() != crate::shaders::Half::F16 {
            return false;
        }
        match std::env::var("QALIGN_F16_KERNEL")
            .ok()
            .as_deref()
            .map(str::trim)
            .map(str::to_ascii_lowercase)
            .as_deref()
        {
            Some("0" | "off" | "no" | "false") => false,
            Some("1" | "on" | "yes" | "true") | None => self.has_f16(),
            Some(_) => self.has_f16(),
        }
    }

    /// Whether to use the 128-bit `vec4<u32>` loader on `128x128` GEMM tiles.
    ///
    /// Enabled by default on modern GPUs (`SHADER_F16` adapters) and always
    /// used on `64x64` / native-`f16` tiles; legacy Pascal GPUs stay on the
    /// 2-row-per-warp scalar loader by default so they keep zero regression,
    /// with `QALIGN_VEC4_GEMM=0/1` available for paired A/B testing.
    pub fn use_vec4_gemm(&self) -> bool {
        match std::env::var("QALIGN_VEC4_GEMM")
            .ok()
            .as_deref()
            .map(str::trim)
            .map(str::to_ascii_lowercase)
            .as_deref()
        {
            Some("0" | "off" | "no" | "false") => false,
            Some("1" | "on" | "yes" | "true") => true,
            _ => self.has_f16(),
        }
    }

    /// One-line description for logs and reports.
    pub fn describe(&self) -> String {
        format!(
            "{} ({:?}, {:?}) | {} {} | wg workgroup storage {} B, maxStorageBufferBindingSize {} MiB",
            self.info.name,
            self.info.backend,
            self.info.device_type,
            self.info.driver,
            self.info.driver_info,
            self.limits.max_compute_workgroup_storage_size,
            self.limits.max_storage_buffer_binding_size / (1024 * 1024),
        )
    }

    /// Storage buffer sized `bytes` rounded up to a 16-byte multiple.
    pub fn storage(&self, label: &str, bytes: u64) -> wgpu::Buffer {
        let size = (bytes + 15) & !15;
        self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some(label),
            size: size.max(16),
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_DST
                | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        })
    }

    pub fn uniform(&self, label: &str, bytes: u64) -> wgpu::Buffer {
        let size = (bytes + 15) & !15;
        self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some(label),
            size: size.max(16),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        })
    }

    /// Runtime-sized deferred write (queue ordering makes it visible to work
    /// submitted afterwards).  For multi-megabyte *load-time* transfers use
    /// [`Gpu::uploader`] instead — deferred staging must be bounded.
    pub fn upload(&self, buf: &wgpu::Buffer, data: &[u8]) {
        self.queue.write_buffer(buf, 0, data);
    }

    /// [`Gpu::upload`] at an explicit offset — for uniform buffers carrying one
    /// cfg per dispatch slot (see `decoder::prefill`'s slab cfgs).
    pub fn write_at(&self, buf: &wgpu::Buffer, offset: u64, data: &[u8]) {
        self.queue.write_buffer(buf, offset, data);
    }

    /// Submit an empty command buffer and wait for the queue to drain.  This
    /// retires every deferred `write_buffer` copy and frees their staging.
    pub fn flush(&self) -> Result<()> {
        self.pump()?;
        self.device
            .poll(wgpu::PollType::wait_indefinitely())
            .context("poll for flush")?;
        Ok(())
    }

    /// Submit without waiting.
    ///
    /// `queue.write_buffer` only *stages* its copies; they do not start moving
    /// until the next submission.  A load that stages a whole model and submits
    /// once therefore leaves the bus idle through every conversion and every
    /// memcpy and then pays the entire transfer at the end — the pump is what
    /// lets the DMA of one chunk run against the host preparing the next.
    pub fn pump(&self) -> Result<()> {
        let enc = self.device.create_command_encoder(&Default::default());
        self.queue.submit([enc.finish()]);
        Ok(())
    }

    /// Start a bulk upload session (load-time weight transfer).
    pub fn uploader(&self) -> BulkUpload<'_> {
        BulkUpload {
            gpu: self,
            pending: 0,
        }
    }

    pub fn readback(&self, buf: &wgpu::Buffer, bytes: u64) -> Result<Vec<u8>> {
        let size = (bytes + 3) & !3;
        let staging = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("readback"),
            size: size.max(4),
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let mut enc = self.device.create_command_encoder(&Default::default());
        enc.copy_buffer_to_buffer(buf, 0, &staging, 0, size.max(4));
        self.queue.submit([enc.finish()]);

        let slice = staging.slice(..);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |r| {
            let _ = tx.send(r);
        });
        self.device
            .poll(wgpu::PollType::wait_indefinitely())
            .context("poll for readback")?;
        rx.recv()
            .context("map callback dropped")?
            .context("map buffer")?;
        let mut data = slice.get_mapped_range()?.to_vec();
        // `BufferSlice` is `Copy`, so an explicit `drop` here would be a no-op —
        // the map is released by `staging.unmap()` below, not by dropping this.
        staging.unmap();
        data.truncate(bytes as usize);
        Ok(data)
    }

    /// Compile a WGSL module + compute pipeline, surfacing validation errors
    /// instead of letting them turn into an opaque panic.  `layout` attaches an
    /// explicit pipeline layout — required when one bind group is shared across
    /// sibling pipelines, since wgpu's implicit layouts are pipeline-exclusive.
    ///
    /// The run's 16-bit storage format is prepended here, once, in front of
    /// whatever the caller wrote: every kernel unpacks and packs through
    /// `unpack_h` / `pack_h`, so the format is a single choice for the whole
    /// process ([`crate::shaders::half`]) rather than a parameter on ~33 shader
    /// builders.
    pub fn pipeline(
        &self,
        label: &str,
        wgsl: &str,
        entry: &str,
        layout: Option<&wgpu::PipelineLayout>,
    ) -> Result<wgpu::ComputePipeline> {
        let source = assemble_wgsl(crate::shaders::half().prelude(), wgsl);
        let guard = self.device.push_error_scope(wgpu::ErrorFilter::Validation);
        let module = self
            .device
            .create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some(label),
                source: wgpu::ShaderSource::Wgsl(source.into()),
            });
        let pipe = self
            .device
            .create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(label),
                layout,
                module: &module,
                entry_point: Some(entry),
                compilation_options: Default::default(),
                cache: self.pipeline_cache.as_ref(),
            });
        let err = pollster::block_on(guard.pop());
        if let Some(e) = err {
            bail!("pipeline {label} failed validation: {e}");
        }
        Ok(pipe)
    }

    /// 一批管线并行建（键是 label）。
    ///
    /// 每条作业彼此独立（同一个 device、不共享 bind group），重活在驱动侧编译，
    /// 就在调用线程上跑、不持锁 —— 所以这是装载里唯一能按核数摊平的阶段。
    ///
    /// 实测（同机同卡，24 条 shader）：逐条 6.4 s，铺到 20 个线程 1.15 s。
    /// 本 crate 的对齐器是 30 条（音频塔 14 + 解码器 16）。
    ///
    /// 出错时带上出错那条的 label，读起来与逐条构建一致。
    pub fn pipelines(
        &self,
        jobs: &[PipeJob<'_>],
    ) -> Result<std::collections::HashMap<String, wgpu::ComputePipeline>> {
        use std::sync::atomic::{AtomicUsize, Ordering};

        if jobs.is_empty() {
            return Ok(std::collections::HashMap::new());
        }
        let workers = std::thread::available_parallelism()
            .map_or(4, |n| n.get())
            .min(jobs.len());
        let next = AtomicUsize::new(0);
        let slots: Vec<std::sync::OnceLock<Result<wgpu::ComputePipeline>>> = (0..jobs.len())
            .map(|_| std::sync::OnceLock::new())
            .collect();
        std::thread::scope(|scope| {
            for _ in 0..workers {
                scope.spawn(|| loop {
                    let i = next.fetch_add(1, Ordering::Relaxed);
                    let Some(job) = jobs.get(i) else { break };
                    let built = self
                        .pipeline(job.label, &job.wgsl, job.entry, job.layout)
                        .with_context(|| format!("build pipeline {}", job.label));
                    let _ = slots[i].set(built);
                });
            }
        });
        let mut out = std::collections::HashMap::with_capacity(jobs.len());
        for (slot, job) in slots.into_iter().zip(jobs) {
            let pipe = slot
                .into_inner()
                .expect("every job is picked up by a worker")?;
            if out.insert(job.label.to_string(), pipe).is_some() {
                bail!("duplicate pipeline label {:?}", job.label);
            }
        }
        Ok(out)
    }
}

/// [`Gpu::pipelines`] 的一条作业。
///
/// WGSL 是 owned 的：生成器每次返回新的 `String`，而这批作业比生成它的表达式
/// 活得久。
pub struct PipeJob<'a> {
    pub label: &'a str,
    pub wgsl: String,
    pub entry: &'a str,
    pub layout: Option<&'a wgpu::PipelineLayout>,
}

impl<'a> PipeJob<'a> {
    pub fn new(
        label: &'a str,
        wgsl: String,
        entry: &'a str,
        layout: Option<&'a wgpu::PipelineLayout>,
    ) -> Self {
        Self {
            label,
            wgsl,
            entry,
            layout,
        }
    }
}

/// Where the pipeline cache for this adapter lives: one file per
/// (vendor, device, backend, driver) under the user's cache directory.  The blob
/// is only valid for the driver that produced it, so the driver version is part
/// of the key.
fn pipeline_cache_path(info: &wgpu::AdapterInfo) -> Option<std::path::PathBuf> {
    let root = std::env::var_os("QASR_CACHE_DIR")
        .map(std::path::PathBuf::from)
        .or_else(|| std::env::var_os("LOCALAPPDATA").map(std::path::PathBuf::from))
        .or_else(|| std::env::var_os("XDG_CACHE_HOME").map(std::path::PathBuf::from))
        .or_else(|| std::env::var_os("HOME").map(|h| std::path::PathBuf::from(h).join(".cache")))
        .or_else(|| Some(std::env::temp_dir()))?;
    let key = format!(
        "{:04x}-{:04x}-{:?}-{}",
        info.vendor,
        info.device,
        info.backend,
        info.driver_info.replace(['\\', '/', ':', ' '], "_")
    );
    Some(
        root.join("qwen3-aligner-wgpu")
            .join(format!("{key}.pipeline_cache")),
    )
}

/// Outstanding deferred-copy bytes tolerated before a flush.  wgpu defers every
/// `queue.write_buffer` to the next submit and holds the staging until then, so a
/// multi-GiB load in one submit overflows VRAM on WDDM; stage a bounded amount,
/// then submit and wait to retire it.
const STAGING_BUDGET: u64 = 256 << 20;

/// Load-time upload session with bounded outstanding staging.  Route every
/// model-load transfer through one of these (`Gpu::uploader`); runtime-sized
/// writes (rope tables, token slots, KV seeding) use the deferred [`Gpu::upload`]
/// path, where queue ordering already guarantees visibility.
pub struct BulkUpload<'a> {
    gpu: &'a Gpu,
    pending: u64,
}

impl<'a> BulkUpload<'a> {
    /// Allocate a 16B-padded storage buffer (as [`Gpu::storage`]).
    pub fn storage(&self, label: &str, bytes: u64) -> wgpu::Buffer {
        self.gpu.storage(label, bytes)
    }

    /// Allocate a uniform buffer (as [`Gpu::uniform`]).
    pub fn uniform(&self, label: &str, bytes: u64) -> wgpu::Buffer {
        self.gpu.uniform(label, bytes)
    }

    /// Stage `data` into `buf`.  Pieces larger than the budget are split so a
    /// single staging buffer can never exceed it.
    ///
    /// Every [`STAGING_BUDGET`] bytes the staged copies are *submitted* — not
    /// waited on — so their DMA runs while the caller converts and stages the
    /// next chunk.  Without that the whole transfer lands on the final
    /// [`Self::finish`]: see [`Gpu::pump`].  The budget is what bounds how much
    /// can be in flight.
    pub fn upload(&mut self, buf: &wgpu::Buffer, data: &[u8]) -> Result<()> {
        self.upload_at(buf, 0, data)
    }

    /// [`Self::upload`] at an explicit offset — so a fused matrix (`q|k|v`,
    /// `gate|up`) can be written part by part instead of being concatenated on
    /// the host first.  The offset must be a multiple of 4 (wgpu's copy
    /// alignment); every f16 row is a multiple of 2, and every call site here
    /// passes whole matrices.
    pub fn upload_at(&mut self, buf: &wgpu::Buffer, offset: u64, data: &[u8]) -> Result<()> {
        anyhow::ensure!(
            offset.is_multiple_of(4),
            "upload offset {offset} is not 4-byte aligned"
        );
        let budget = (STAGING_BUDGET as usize).max(1);
        let mut off = offset;
        for piece in data.chunks(budget) {
            if self.pending + piece.len() as u64 > STAGING_BUDGET {
                self.pump()?;
            }
            let t = std::time::Instant::now();
            self.gpu.queue.write_buffer(buf, off, piece);
            crate::load_trace::transfer::add_write(
                t.elapsed().as_nanos() as u64,
                piece.len() as u64,
            );
            self.pending += piece.len() as u64;
            off += piece.len() as u64;
        }
        Ok(())
    }

    /// Allocate a storage buffer and fill it from `pieces`, each `(offset, bytes)`.
    ///
    /// The pieces come straight out of [`crate::weights`] in the layout the
    /// kernels want, so a fused matrix is never materialised twice: an f16
    /// checkpoint contributes its own mapped bytes, a bf16 one a single
    /// narrowing pass into the destination layout.
    pub fn upload_pieces(
        &mut self,
        label: &str,
        pieces: &[(u64, bytes::Bytes)],
    ) -> Result<wgpu::Buffer> {
        let total: u64 = pieces.iter().map(|(_, b)| b.len() as u64).sum();
        let buf = self.storage(label, total);
        for (off, data) in pieces {
            self.upload_at(&buf, *off, data)?;
        }
        Ok(buf)
    }

    /// Retire whatever is still staged.  Call before the first real dispatch.
    pub fn finish(mut self) -> Result<()> {
        if self.pending > 0 {
            self.flush()?;
        }
        Ok(())
    }

    /// Submit the staged copies without waiting for them.
    fn pump(&mut self) -> Result<()> {
        let t = std::time::Instant::now();
        self.gpu.pump()?;
        crate::load_trace::transfer::add_submit(t.elapsed().as_nanos() as u64);
        self.pending = 0;
        Ok(())
    }

    /// Submit and wait — the last one, where the transfer really is the wait.
    fn flush(&mut self) -> Result<()> {
        let t = std::time::Instant::now();
        self.gpu.flush()?;
        crate::load_trace::transfer::add_wait(t.elapsed().as_nanos() as u64);
        self.pending = 0;
        Ok(())
    }
}

/// Put WGSL `enable` directives ahead of the process-wide half prelude.
///
/// WGSL requires module-scope `enable` directives before declarations.  A
/// shader builder may emit them at the top of its own source, while the
/// prelude starts with `fn unpack_h`, so prepending the prelude naively would
/// make an otherwise valid shader fail to parse.
pub(crate) fn assemble_wgsl(prelude: &str, wgsl: &str) -> String {
    let mut rest = wgsl;
    let mut enables = String::new();
    loop {
        let trim = rest.trim_start_matches([' ', '\t', '\r', '\n']);
        if !trim.starts_with("enable ") {
            break;
        }
        let Some(end) = trim.find(';') else { break };
        let (directive, tail) = trim.split_at(end + 1);
        enables.push_str(directive.trim());
        enables.push('\n');
        rest = tail;
    }
    format!("{enables}{prelude}{rest}")
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::shaders::Half;

    #[test]
    fn auto_orders_discrete_before_integrated() {
        use wgpu::DeviceType::{Cpu, DiscreteGpu, IntegratedGpu, VirtualGpu};
        assert!(device_class(DiscreteGpu) < device_class(IntegratedGpu));
        assert!(device_class(IntegratedGpu) < device_class(VirtualGpu));
        assert!(device_class(VirtualGpu) < device_class(Cpu));
    }

    // -----------------------------------------------------------------------
    // Backend probing plan
    //
    // Which backends get a `wgpu::Instance` is pure policy, and the policy is
    // what keeps an unused OpenGL instance (and its vendor ICD) from being
    // loaded and pinned for the life of the process.  No GPU is touched below.
    // -----------------------------------------------------------------------

    /// The plan as `[backends per tier]`, for readable assertions.
    fn tiers(plan: &[BackendTier]) -> Vec<Vec<wgpu::Backend>> {
        plan.iter().map(|tier| tier.backends.clone()).collect()
    }

    #[test]
    fn primary_tier_is_os_ordered_and_never_gl() {
        let apple = cfg!(any(target_os = "macos", target_os = "ios"));
        let expected: &[wgpu::Backend] = if apple {
            &[wgpu::Backend::Metal, wgpu::Backend::Vulkan]
        } else {
            &[wgpu::Backend::Vulkan, wgpu::Backend::Metal]
        };
        assert_eq!(primary_backends(), expected);
        assert!(!primary_backends().contains(&wgpu::Backend::Gl));
    }

    #[test]
    fn compat_tier_is_dx12_on_windows_only() {
        if cfg!(target_os = "windows") {
            assert_eq!(compat_backends(), &[wgpu::Backend::Dx12]);
        } else {
            assert!(compat_backends().is_empty());
        }
    }

    #[test]
    fn fallback_tier_is_gl_and_last() {
        assert_eq!(fallback_backends(), &[wgpu::Backend::Gl]);
        let plan = backend_plan(None);
        assert_eq!(plan.last().unwrap().backends, vec![wgpu::Backend::Gl]);
        assert!(plan[..plan.len() - 1]
            .iter()
            .all(|tier| !tier.backends.contains(&wgpu::Backend::Gl)));
    }

    #[test]
    fn explicit_runtime_plans_probe_that_backend_alone() {
        for api in [
            wgpu::Backend::Vulkan,
            wgpu::Backend::Metal,
            wgpu::Backend::Gl,
            wgpu::Backend::Dx12,
        ] {
            let selector = DeviceSelector::Runtime { api, index: 1 };
            assert_eq!(tiers(&backend_plan(Some(&selector))), vec![vec![api]]);
        }
    }

    #[test]
    fn unpinned_plans_are_native_then_compat_then_gl() {
        let expected: Vec<Vec<wgpu::Backend>> =
            [primary_backends(), compat_backends(), fallback_backends()]
                .into_iter()
                .filter(|tier| !tier.is_empty())
                .map(|tier| tier.to_vec())
                .collect();
        for selector in [
            None,
            Some(DeviceSelector::Auto),
            Some(DeviceSelector::Cpu),
            Some(DeviceSelector::Index(1)),
            Some(DeviceSelector::Name("nvidia".into())),
        ] {
            let plan = tiers(&backend_plan(selector.as_ref()));
            assert_eq!(plan, expected, "{selector:?}");
            assert!(plan.iter().all(|tier| !tier.is_empty()), "{selector:?}");
        }
    }

    #[test]
    fn api_rank_follows_the_probe_order() {
        let apple = cfg!(any(target_os = "macos", target_os = "ios"));
        if apple {
            assert!(api_rank(wgpu::Backend::Metal) < api_rank(wgpu::Backend::Vulkan));
        } else {
            assert!(api_rank(wgpu::Backend::Vulkan) < api_rank(wgpu::Backend::Metal));
        }
        // Ranking has to agree with the tier order, or the adapter `auto` picks
        // would not be `#0` of the listing.
        for tier in [primary_backends(), compat_backends(), fallback_backends()] {
            let ranks: Vec<u8> = tier.iter().map(|backend| api_rank(*backend)).collect();
            assert!(ranks.windows(2).all(|pair| pair[0] <= pair[1]), "{ranks:?}");
        }
        for backend in primary_backends().iter().chain(compat_backends()) {
            assert!(
                api_rank(*backend) < api_rank(wgpu::Backend::Gl),
                "{backend:?}"
            );
        }
    }

    #[test]
    fn no_backend_is_probed_twice() {
        for selector in [None, Some(DeviceSelector::Auto), Some(DeviceSelector::Cpu)] {
            let mut seen: Vec<wgpu::Backend> = Vec::new();
            for tier in backend_plan(selector.as_ref()) {
                for backend in tier.backends {
                    assert!(!seen.contains(&backend), "{backend:?} probed twice");
                    seen.push(backend);
                }
            }
        }
    }

    #[test]
    fn every_gpu_class_stops_the_tier_walk() {
        use wgpu::DeviceType::{Cpu, DiscreteGpu, IntegratedGpu, VirtualGpu};
        assert!(is_real_gpu(DiscreteGpu));
        // The bug this guards: stopping only on a discrete GPU walked iGPU-only
        // laptops and Apple Silicon on into D3D12 and WGL.
        assert!(is_real_gpu(IntegratedGpu));
        assert!(is_real_gpu(VirtualGpu));
        assert!(!is_real_gpu(Cpu));
        assert!(!is_real_gpu(wgpu::DeviceType::Other));
    }

    #[test]
    fn assemble_wgsl_hoists_enable_directives() {
        let src = "\n  enable f16;\nenable subgroups;\n\nfn gemm() {}\n";
        let out = assemble_wgsl(Half::F16.prelude(), src);
        assert!(out.starts_with("enable f16;\nenable subgroups;\n"));
        assert!(out.find("enable f16;").unwrap() < out.find("fn unpack_h").unwrap());
        assert!(out.find("enable subgroups;").unwrap() < out.find("fn unpack_h").unwrap());
        assert!(out.ends_with("fn gemm() {}\n"));
    }

    #[test]
    fn assemble_wgsl_leaves_plain_shaders_unchanged() {
        let src = "fn gemm() {}\n";
        assert_eq!(
            assemble_wgsl(Half::F16.prelude(), src),
            format!("{}{src}", Half::F16.prelude())
        );
    }

    #[test]
    fn backend_policy_is_auto_cpu_or_required_gpu() {
        assert_eq!(Backend::parse("").unwrap(), Backend::Auto);
        assert_eq!(Backend::parse("auto").unwrap(), Backend::Auto);
        assert_eq!(Backend::parse("cpu").unwrap(), Backend::Cpu);
        assert_eq!(
            Backend::parse("GPU").unwrap(),
            Backend::Gpu(DeviceSelector::Auto)
        );
        assert!(DeviceSelector::parse("gpu").is_err());
        assert_eq!(
            Backend::parse("vulkan:1").unwrap(),
            Backend::Gpu(DeviceSelector::Runtime {
                api: wgpu::Backend::Vulkan,
                index: 1
            })
        );
        assert_eq!(Backend::from_selector(DeviceSelector::Auto), Backend::Auto);
        assert_eq!(Backend::from_selector(DeviceSelector::Cpu), Backend::Cpu);
        assert_eq!(
            Backend::from_selector(DeviceSelector::Name("p104".into())),
            Backend::Gpu(DeviceSelector::Name("p104".into()))
        );
    }
}
