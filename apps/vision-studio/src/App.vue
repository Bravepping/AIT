<script setup lang="ts">
import { computed, nextTick, onMounted, onUnmounted, ref, shallowRef, watch } from 'vue'
import { Channel, invoke, isTauri } from '@tauri-apps/api/core'
import { engines, type Engine, type Command, type MonitorCommand, type WorkerEvent, type Stream,
  type Inference, type Backend, type Gpu, type KmBox, type DryRun } from './protocol'
import { classIds, newProfile, migrateProfile, makeBackup, parseBackup, crosshairPresets, defaultCrosshair,
  parseCrosshair, type Profile, type Preferences, type Backup, type CrosshairColor } from './configuration'

const engineOptions = engines
const holdDiagnostics = import.meta.env.VITE_KMBOX_HOLD_DIAGNOSTICS === '1'
const pages = ['总览', '设备与推理', '方案配置', '准星与校准', '运行日志'] as const
type Page = typeof pages[number]
const page = ref<Page>('总览')
const pageDescriptions: Record<Page, string> = {
  '总览': '实机画面预览、一键启停与真实/模拟跟随状态监控',
  '设备与推理': '连接设备 A 画面、KMBox 硬件盒子与显卡 AI 推理后端',
  '方案配置': '设置触发按键、锁定部位、游戏灵敏度倍率与瞄准手感曲线',
  '准星与校准': '配置切枪防误锁（准星颜色检测）与 KMBox 像素位移基准校准',
  '运行日志': '筛选性能统计、故障停机诊断记录与导出日志',
}
const pointerKeys = ['左键', '右键', '中键', 'Mouse4', 'Mouse5']
const previewRates = [5, 10, 15, 30, 60]
type Source = { name: string; url: string; key: string }
const profilesKey = 'vision-v11-profiles'
function saved<T>(key: string, fallback: T): T {
  try { return JSON.parse(localStorage.getItem(key) ?? 'null') ?? fallback }
  catch { return fallback }
}
const profiles = ref(saved(profilesKey, [newProfile(1)]))
if (!Array.isArray(profiles.value) || !profiles.value.length) profiles.value = [newProfile(1)]
profiles.value = profiles.value.map(migrateProfile)
const selection = ref(saved('vision-v17-selection', profiles.value[0]!.id))
const profile = computed(() => profiles.value.find((entry) => entry.id === selection.value) ?? profiles.value[0]!)
const profileKeys = (mask: number) => pointerKeys.filter((_, index) => mask & (1 << index)).join(' + ')
const enabledClasses = ref(saved('vision-v11-enabled-classes', [...classIds]))
const preferencesKey = 'vision-v13-settings'
const preferences = saved<Preferences>(preferencesKey, {
  boxAddress: '', boxPort: '' as number | '', boxUuid: '', monitorPort: 12345,
  engine: 'TensorRT' as Engine, model: '1013v26s_640.onnx', source: '', preview: 30, crosshair: defaultCrosshair(),
})
const crosshair = ref(loadCrosshair())
function loadCrosshair() {
  try { return parseCrosshair(preferences.crosshair) }
  catch { return defaultCrosshair() }
}
const boxAddress = ref(preferences.boxAddress ?? '')
const boxPort = ref<number | ''>(preferences.boxPort ?? '')
const boxUuid = ref(preferences.boxUuid ?? '')
const monitorPort = ref(preferences.monitorPort ?? 12345)
const boxError = ref('')
const configBusy = ref(false)
const backupInput = ref<HTMLInputElement | null>(null)
const previousBackup = ref(saved<Backup | null>('vision-v17-previous-backup', null))
const configStatus = ref('')
const configFailed = ref(false)
const kmBox = shallowRef<KmBox | null>(null)
const xyRecoveryPending = ref(false)
const dryRun = shallowRef<DryRun>({ kind: 'dry_run', state: 'Idle', armed: false, active: false,
  reason: '等待实时状态', candidate: null, mode: 'dry_run', real_control_available: false })
const dryError = ref('')
const stoppingFollowing = ref(false)
const waitingForAxes = ref(false)
const stopFeedback = ref<{ text: string; tone: 'info' | 'warn' | 'error' } | null>(null)
let stopFeedbackTimer: number | undefined
let logExportRevision = 0
const observedX = ref<number | ''>('')
const observedY = ref<number | ''>('')
const desktopWidth = ref<number | ''>('')
const desktopHeight = ref<number | ''>('')
const logFilter = ref<'all' | 'error'>('all')
const startOnOpen = ref(saved('vision-start-on-open', false))
const startingWork = ref(false)
const startupIssues = ref<string[]>([])
const startupSource = ref('')
const realArming = ref(false)
const waitingForRelease = ref(false)
const calibrationStatus = ref('')
const calibrationFailed = ref(false)
const profileError = ref('')
const stateNames: Record<DryRun['state'], string> = {
  Idle: '等待条件', Ready: '已就绪', Armed: '待命触发中', Running: '跟随计算中', Stopped: '已停止', Fault: '异常锁止',
}
const anchorZoneHint = computed(() => {
  const y = profile.value.anchorY
  if (y <= -40) return '框顶附近（高爆头位）'
  if (y <= -20) return '偏上区域（头颈/上胸）'
  if (y <= -5) return '中偏上（上胸口）'
  if (y <= 10) return '目标框正中心'
  return '中偏下（腹部/下半身）'
})
function applyMotionPreset(preset: 'steady' | 'agile' | 'snap') {
  const target = profile.value
  target.deadZoneAxes = undefined
  if (preset === 'steady') {
    target.instantLock = false
    target.snapCooldownMs = 35
    target.maxStep = 24
    target.maxSpeed = 480
    target.acceleration = 4000
    target.deadZonePx = 2
    target.smoothHalfLifeMs = 12
    target.motion = { algorithm: 'pd', derivativeMs: [16, 16], predictionMs: 0, slowRadiusPx: 40, adaptive: true, acquisitionGain: 2.5, transitionPx: 24 }
  } else if (preset === 'agile') {
    target.instantLock = false
    target.snapCooldownMs = 35
    target.maxStep = 24
    target.maxSpeed = 720
    target.acceleration = 8000
    target.deadZonePx = 1.5
    target.smoothHalfLifeMs = 4
    target.motion = { algorithm: 'pd', derivativeMs: [12, 12], predictionMs: 6, slowRadiusPx: 24, adaptive: true, acquisitionGain: 3.2, transitionPx: 20 }
  } else {
    target.instantLock = true
    target.snapCooldownMs = 35
    target.maxStep = 400
    target.maxSpeed = 640
    target.acceleration = 6000
    target.deadZonePx = 2
    target.smoothHalfLifeMs = 8
    target.motion = { algorithm: 'pd', derivativeMs: [14, 14], predictionMs: 4, slowRadiusPx: 32, adaptive: true, acquisitionGain: 1.5, transitionPx: 16 }
  }
}
const conflicts = computed(() => profiles.value.filter((entry) => entry.enabled && profiles.value.some((other) =>
  other.enabled && other.id !== entry.id && other.mask === entry.mask)))
const candidate = computed(() => dryRun.value.candidate)
const backend = shallowRef<Backend | null>(null)
const gpu = shallowRef<Gpu | null>(null)
const workerState = ref('starting')
const workerError = ref('')
const providers = ref<Engine[]>([])
const requestedEngine = ref<Engine>(engineOptions.includes(preferences.engine) ? preferences.engine : 'TensorRT')
const activeEngine = ref('')
const modelStatus = ref('模型未加载')
const loadingModel = ref(false)
const unloadingModel = ref(false)
const modelError = ref(false)
const inferenceManuallyStopped = ref(false)
const selectedModel = ref(preferences.model || '1013v26s_640.onnx')
const modelFiles = ref<string[]>([])
const discovering = ref(false)
const discoveryError = ref('')
const sourceOptions = ref<Source[]>([])
const sourceSelection = ref('')
const preferredSource = ref(preferences.source ?? '')
const streamState = ref('idle')
const streamLabel = ref('未连接 NDI')
const stream = shallowRef<Stream | null>(null)
const rangeDiagram = computed(() => {
  const item = candidate.value
  const rawW = item?.dimensions?.[0] ?? stream.value?.width ?? 0
  const rawH = item?.dimensions?.[1] ?? stream.value?.height ?? 0
  const hasLiveDims = rawW > 0 && rawH > 0
  const [width, height] = hasLiveDims ? [rawW, rawH] : [640, 640]
  const [x, y] = item?.reference ?? [width * profile.value.referenceX / 100, height * profile.value.referenceY / 100]
  const radius = item?.range_px ?? Math.min(width, height) * (profile.value.dynamicRange ?? profile.value.rangePercent) / 200
  return {
    aspectRatio: `${width} / ${height}`,
    offlineFallback: !hasLiveDims,
    ring: { left: `${x / width * 100}%`, top: `${y / height * 100}%`,
      width: `${2 * radius / width * 100}%`, height: `${2 * radius / height * 100}%` },
    anchor: item ? { left: `${item.normalized[0] * 100}%`, top: `${item.normalized[1] * 100}%` } : null,
  }
})
const inference = shallowRef<(Inference & { fps?: number }) | null>(null)
const previewRate = ref(0)
const preferredPreview = ref(previewRates.includes(preferences.preview) ? preferences.preview : 30)
const showPreviewRange = ref(preferences.showRange ?? true)
const showPreviewBoxes = ref(preferences.showBoxes ?? true)
const previewImage = ref('')
const previewNaturalDims = ref<[number, number] | null>(null)
const crosshairSampling = ref<{ colorId: number; request: number | null; previousPreviewRate: number } | null>(null)
const crosshairSampleMessage = ref('')
const crosshairSyncError = ref(false)
let crosshairSampleId = 0
let crosshairSync = Promise.resolve()
const previewFrames = ref(0)
const cudaChecking = ref(false)
const cudaStatus = ref('')
const logs = shallowRef<{ at: Date; text: string; level: string }[]>([])
const logPath = ref('')
const logError = ref('')
const deviceAOperation = ref(false)

let session = 0
let sourceRevision = 0
let modelRevision = 0
let previewRevision = 0
let lastPreviewRateLogged = 0

function onPreviewImageLoad(event: Event) {
  const image = event.currentTarget as HTMLImageElement
  if (image.naturalWidth > 0 && image.naturalHeight > 0) {
    previewNaturalDims.value = [image.naturalWidth, image.naturalHeight]
  }
}

function bitCount(mask: number) {
  let count = 0
  for (let bits = mask; bits > 0; bits &= bits - 1) count++
  return count
}

const heldHotkeyProfile = computed<Profile | null>(() => {
  const currentKmBox = kmBox.value
  if (!currentKmBox || currentKmBox.buttons <= 0 || currentKmBox.age_ms > 1200) return null
  let chosen: Profile | null = null
  let bestBits = -1
  for (const entry of profiles.value) {
    if (!entry.enabled || entry.mask <= 0 || (currentKmBox.buttons & entry.mask) !== entry.mask) continue
    const bits = bitCount(entry.mask)
    if (bits > bestBits) {
      chosen = entry
      bestBits = bits
    }
  }
  return chosen
})

const activePreviewProfile = computed<Profile | null>(() => {
  if (dryRun.value.armed) {
    if (!dryRun.value.active) return null
    return profiles.value.find(entry => entry.id === dryRun.value.profile_id) ?? null
  }
  return heldHotkeyProfile.value
})

const previewDims = computed<[number, number] | null>(() => {
  const item = candidate.value
  if (item?.dimensions[0] && item.dimensions[1]) return item.dimensions
  if (stream.value?.width && stream.value?.height) return [stream.value.width, stream.value.height]
  return previewNaturalDims.value
})

const previewStageStyle = computed<Record<string, string> | undefined>(() => {
  const dims = previewDims.value
  if (!dims) return undefined
  const [width, height] = dims
  if (width <= 0 || height <= 0) return undefined
  return {
    aspectRatio: `${width} / ${height}`,
    '--preview-ar': String(width / height),
  }
})

const previewRangeOverlay = computed(() => {
  if (!showPreviewRange.value || crosshairSampling.value || !previewImage.value) return null
  const activeProfile = activePreviewProfile.value
  if (!activeProfile) return null
  const dims = previewDims.value
  if (!dims) return null
  const [width, height] = dims
  if (width <= 0 || height <= 0) return null
  const matchedCandidate = candidate.value && candidate.value.profile_id === activeProfile.id ? candidate.value : null
  const [cx, cy] = matchedCandidate?.reference ?? [width * activeProfile.referenceX / 100, height * activeProfile.referenceY / 100]
  const basePercent = activeProfile.dynamicRange !== undefined
    ? Math.min(activeProfile.dynamicRange, activeProfile.rangePercent)
    : activeProfile.rangePercent
  const radius = matchedCandidate?.range_px ?? Math.min(width, height) * basePercent / 200
  const maxRadius = activeProfile.dynamicRange !== undefined
    ? Math.min(width, height) * activeProfile.rangePercent / 200
    : null
  const unit = Math.min(width, height)
  return {
    width,
    height,
    cx,
    cy,
    radius,
    maxRadius: maxRadius !== null && maxRadius > radius + 0.5 ? maxRadius : null,
    crossHalf: Math.max(4, unit * 0.015),
    anchorRadius: Math.max(3, unit * 0.008),
    anchor: matchedCandidate ? matchedCandidate.anchor : null,
    profileName: activeProfile.name,
    paused: !!dryRun.value.crosshair_paused,
  }
})
let recentInference: { at: number; runs: number } | null = null
let channel: Channel<WorkerEvent> | null = null
let nextHealthLog = 0
let nextCandidateLog = 0
let controlsRevision = 0
let pendingRealStart: AbortController | null = null
let profileSync: Promise<boolean> = Promise.resolve(true)

const ready = computed(() => workerState.value === 'ready')
const crosshairProfile = computed<Profile>((previous) => {
  const active = profiles.value.find(entry => entry.id === dryRun.value.crosshair_profile_id)
  if (active) return active
  // Keep the last ROI warm during real standby until a hotkey chooses its own profile.
  if (dryRun.value.mode === 'real' && previous && dryRun.value.real_armed_profiles?.includes(previous.id)) return previous
  return profile.value
})
const crosshairStatus = computed(() => {
  if (!crosshair.value.enabled) return '未启用'
  const gateEnabled = crosshairProfile.value.useCrosshairCheck
  const prefix = gateEnabled ? '' : '仅观察 · '
  if (gateEnabled && dryRun.value.crosshair_paused) return '未检测到准星（已暂停）'
  if (dryRun.value.crosshair_found === true) return `${prefix}已识别准星（${dryRun.value.crosshair_pixels ?? 0} px）`
  if (dryRun.value.crosshair_found === false) {
    return gateEnabled && dryRun.value.active ? '暂未看到准星（容错缓冲中）' : `${prefix}未识别到准星`
  }
  return `${prefix}等待画面检测`
})
const crosshairCommand = computed<Extract<Command, { cmd: 'crosshair' }>>(() => {
  const settings = crosshair.value
  function percent(value: number) {
    return Number.isFinite(value) ? Math.min(100, Math.max(0, value)) : 50
  }
  return {
    cmd: 'crosshair', enabled: settings.enabled, mode: settings.mode,
    center_pct: [percent(crosshairProfile.value.referenceX), percent(crosshairProfile.value.referenceY)],
    radius_px: settings.radiusPx, min_pixels: settings.minPixels,
    max_offset_px: settings.maxOffsetPx, grace_frames: settings.graceFrames,
    colors: settings.colors.filter(color => color.enabled).map(color => [...color.rgb, color.tolerance]),
  }
})
const workReady = computed(() => streamState.value === 'live' && !!activeEngine.value &&
  !unloadingModel.value && !modelError.value && !!kmBox.value?.connected && kmBox.value.monitoring && !kmBox.value.halted)
const modelControlsBusy = computed(() => !ready.value || loadingModel.value || unloadingModel.value || startingWork.value)
const restoringAxes = computed(() => waitingForAxes.value || kmBox.value?.xy_status === 'restoring')
const canStopFollowing = computed(() => !stoppingFollowing.value && !waitingForAxes.value &&
  (dryRun.value.armed || dryRun.value.mode === 'real' || realArming.value))
const stopFollowingLabel = computed(() => restoringAxes.value && !canStopFollowing.value ? '正在解除屏蔽…'
  : stoppingFollowing.value ? '正在停止…' : realArming.value ? '取消跟随启动' : '停止跟随')
const followingStatus = computed(() => {
  if (restoringAxes.value) return { tone: 'warn', text: '恢复手移中' }
  if (stoppingFollowing.value) return { tone: 'warn', text: '正在停止' }
  if (realArming.value) return { tone: 'warn', text: '准备真实跟随' }
  if (dryRun.value.state === 'Fault') return { tone: 'bad', text: '异常暂停' }
  if (dryRun.value.mode === 'real') return dryRun.value.active
    ? { tone: 'ok', text: '真实跟随中' } : { tone: 'warn', text: '真移待命中' }
  if (dryRun.value.armed) return { tone: 'ok', text: '模拟测试中' }
  return { tone: 'idle', text: '未开启跟随' }
})
const xyStatus = computed(() => {
  switch (kmBox.value?.xy_status) {
    case 'masking': return '正在等待屏蔽 X/Y 的应答'
    case 'masked': return '物理 X/Y 已屏蔽 · KMBox 已应答'
    case 'restoring': return '正在等待解除 X/Y 屏蔽的应答'
    case 'restored': return '物理 X/Y 屏蔽已解除 · KMBox 已应答'
    default: return xyRecoveryPending.value ? '物理 X/Y 恢复待确认 · 请重连原 KMBox' : ''
  }
})
const realStandbyProfiles = computed(() => profiles.value.filter(entry => entry.enabled && entry.mode === 'hold'))
const enabledToggleProfiles = computed(() => profiles.value.filter(entry => entry.enabled && entry.mode === 'toggle'))
const armedProfiles = computed(() => realStandbyProfiles.value.filter(entry => dryRun.value.real_armed_profiles?.includes(entry.id)))
const realStartBlocked = computed(() => {
  if (!realStandbyProfiles.value.length) return '请在热键管理中至少启用一个「按住执行」方案。'
  for (const entry of realStandbyProfiles.value) {
    if (!entry.mask) return `${entry.name}：请为待命方案设置热键。`
    const hasClass = enabledClasses.value.some(id =>
      entry.scope === 'all' || (entry.scope === 'single' ? id === entry.single : entry.classes.includes(id)))
    if (!hasClass) return `${entry.name}：请在目标识别中至少选择一个类别。`
  }
  const uncalibrated = uncalibratedStandbyProfiles.value[0]
  if (uncalibrated) return `${uncalibrated.name}：请校准当前 NDI 源、KMBox 和裁剪尺寸。`
  if (kmBox.value?.xy_status === 'restoring') return '请等待 KMBox 确认解除物理 X/Y 屏蔽。'
  return ''
})
const selectedSource = computed(() =>
  sourceOptions.value.find((source) => source.key === sourceSelection.value),
)
function hasCurrentCalibration(entry: Profile) {
  const measurement = entry.calibration
  const video = stream.value
  const device = boxUuid.value.replace(/[:\-]/g, '').trim().toUpperCase()
  if (!measurement?.source || !measurement.device || !measurement.desktop || !measurement.crop) return false
  if (preferredSource.value && measurement.source !== preferredSource.value) return false
  if (device && measurement.device !== device) return false
  const [width, height] = measurement.crop
  if (width <= 0 || height <= 0 || width > measurement.desktop[0] || height > measurement.desktop[1]) return false
  if (streamState.value === 'live' && video?.width && video.height && (width !== video.width || height !== video.height)) return false
  const matchesAxis = (observed: number, gain: number, invert: boolean) =>
    Number.isFinite(observed) && (observed < 0) === invert && Math.abs(10 / Math.abs(observed) - gain) < 0.000001
  return matchesAxis(measurement.observedX, entry.gainX, entry.invertX) &&
    matchesAxis(measurement.observedY, entry.gainY, entry.invertY)
}
const currentCalibrationSite = computed(() => streamState.value === 'live' && !!stream.value?.width &&
  !!stream.value.height && !!preferredSource.value && /^[0-9A-F]{8}$/.test(boxUuid.value.replace(/[:\-]/g, '').trim().toUpperCase()))
const uncalibratedStandbyProfiles = computed(() => realStandbyProfiles.value.filter(entry => !hasCurrentCalibration(entry)))
const standbyCalibrationSource = computed(() => currentCalibrationSite.value && uncalibratedStandbyProfiles.value.length
  ? realStandbyProfiles.value.find(hasCurrentCalibration) : undefined)
const reusableCalibration = computed(() => {
  if (!currentCalibrationSite.value || hasCurrentCalibration(profile.value)) return undefined
  return profiles.value.find(entry => entry.id !== profile.value.id && hasCurrentCalibration(entry))?.calibration
})
const resolution = computed(() =>
  stream.value?.width && stream.value?.height
    ? `${stream.value.width} × ${stream.value.height}`
    : '—',
)
const modelAverage = computed(() => {
  const stats = inference.value
  return stats?.warm_samples !== undefined ? stats.model_avg : stats?.average
})
const ndiHealth = computed(() => {
  if (streamState.value === 'live') return { tone: 'ok', text: stream.value?.width ? `${stream.value.width}×${stream.value.height}` : '已连接' }
  if (streamState.value === 'connecting') return { tone: 'warn', text: '连接中' }
  if (streamState.value === 'lost') return { tone: 'bad', text: '断流' }
  if (streamState.value === 'error') return { tone: 'bad', text: '异常' }
  return { tone: 'idle', text: '未连接' }
})
const engineHealth = computed(() => {
  if (loadingModel.value) return { tone: 'warn', text: '加载中' }
  if (unloadingModel.value) return { tone: 'warn', text: '关闭中' }
  if (modelError.value) return { tone: 'bad', text: '异常' }
  if (activeEngine.value) return { tone: 'ok', text: activeEngine.value }
  return { tone: 'idle', text: inferenceManuallyStopped.value ? '已关闭' : '未加载' }
})
const kmboxHealth = computed(() => {
  if (kmBox.value?.halted) return { tone: 'bad', text: '已锁止' }
  if (kmBox.value?.monitoring) return { tone: 'ok', text: '监控中' }
  if (kmBox.value?.connected) return { tone: 'warn', text: '已连接' }
  return { tone: 'idle', text: '未连接' }
})
const dryRunTone = computed(() => {
  if (dryRun.value.state === 'Fault') return 'bad'
  if (dryRun.value.state === 'Running') return 'ok'
  if (dryRun.value.armed || dryRun.value.state === 'Ready') return 'warn'
  return 'idle'
})
const errorLogCount = computed(() => logs.value.filter(entry => entry.level === 'error').length)
const visibleLogs = computed(() => (logFilter.value === 'error'
  ? logs.value.filter(entry => entry.level === 'error') : logs.value).slice(-200).reverse())

function format(value: number | null | undefined, precision = 1) {
  return typeof value === 'number' && Number.isFinite(value) ? value.toFixed(precision) : '—'
}

function addLog(text: string, level = 'info', at = new Date()) {
  if (!text) return
  logs.value = [...logs.value.slice(-1499), { at, text, level }]
}

function markDeviceAOperation() {
  deviceAOperation.value = !deviceAOperation.value
  addLog(`设备 A 人工操作 · ${deviceAOperation.value ? '开始' : '结束'}（人工标记）`)
}

function asText(error: unknown) {
  return error instanceof Error ? error.message : String(error)
}

function resetStreams() {
  sourceRevision++
  streamState.value = 'idle'
  streamLabel.value = '未连接 NDI'
  stream.value = null
  previewImage.value = ''
  previewNaturalDims.value = null
  inference.value = null
  recentInference = null
}

async function launch() {
  const current = ++session
  resetStreams()
  providers.value = []
  sourceOptions.value = []
  sourceSelection.value = ''
  activeEngine.value = ''
  backend.value = null
  modelStatus.value = inferenceManuallyStopped.value ? '推理已关闭（模型未加载）' : '模型未加载'
  loadingModel.value = unloadingModel.value = modelError.value = false
  discovering.value = false
  cudaChecking.value = false
  cudaStatus.value = ''
  workerError.value = ''
  workerState.value = 'starting'
  previewRate.value = 0
  previewFrames.value = 0
  lastPreviewRateLogged = 0
  if (!isTauri()) {
    workerState.value = 'failed'
    workerError.value = '请在 NDI Vision Control 桌面应用中打开此界面。'
    return
  }
  channel = new Channel<WorkerEvent>()
  channel.onmessage = (message) => {
    if (current === session) readEvent(message)
  }
  try {
    await invoke('start_worker', { events: channel })
  } catch (error) {
    workerState.value = 'failed'
    workerError.value = asText(error)
    addLog(workerError.value, 'error')
  }
}

async function send(command: Command) {
  try {
    await invoke('send_worker', { command })
    return true
  } catch (error) {
    addLog(asText(error), 'error')
    return false
  }
}

async function discover() {
  discoveryError.value = ''
  discovering.value = true
  if (!(await send({ cmd: 'discover' }))) {
    discoveryError.value = '无法发现 NDI 视频源，请查看运行日志。'
    discovering.value = false
  }
}

async function changeStream(source: Source | null | undefined, loadIfNeeded = true) {
  const autoLoad = loadIfNeeded && !inferenceManuallyStopped.value
  const modelAtStart = modelRevision
  resetStreams()
  if (source) {
    streamState.value = 'connecting'
    streamLabel.value = `等待画面 · ${source.name}`
  }
  const ok = await send({
    cmd: 'stream',
    source: sourceRevision,
    name: source?.name ?? '',
    url: source?.url ?? '',
  })
  if (!ok) {
    streamState.value = 'error'
    streamLabel.value = 'NDI 操作失败，详情见运行日志'
  }
  if (ok && source) {
    preferredSource.value = source.name
    if (autoLoad && modelAtStart === modelRevision && !inferenceManuallyStopped.value && !activeEngine.value) await loadModel()
  }
}

async function loadModel() {
  if (!ready.value || loadingModel.value || unloadingModel.value) return
  const revision = ++modelRevision
  const workerSession = session
  const provider = requestedEngine.value
  inferenceManuallyStopped.value = modelError.value = false
  activeEngine.value = ''
  backend.value = null
  loadingModel.value = true
  modelStatus.value = `正在加载 ${provider}`
  inference.value = null
  recentInference = null
  previewImage.value = ''
  previewNaturalDims.value = null
  const ok = await send({ cmd: 'model', model: revision, provider, filename: selectedModel.value })
  if (!ok && session === workerSession && modelRevision === revision && loadingModel.value) {
    loadingModel.value = false
    modelError.value = true
    modelStatus.value = `${provider} 加载请求失败，详情见运行日志`
  }
}

async function unloadModel() {
  if (modelControlsBusy.value || (!activeEngine.value && !modelError.value)) return
  const workerSession = session
  unloadingModel.value = inferenceManuallyStopped.value = true
  modelStatus.value = '正在关闭推理并释放模型…'
  if (dryRun.value.armed || dryRun.value.mode === 'real' || realArming.value) await setDryRun(false)
  if (session !== workerSession || !ready.value) return
  const revision = ++modelRevision
  const ok = await send({ cmd: 'unload_model', model: revision })
  if (!ok && session === workerSession && modelRevision === revision && unloadingModel.value) {
    unloadingModel.value = false
    modelError.value = true
    modelStatus.value = '关闭推理请求失败，详情见运行日志'
  }
}

async function refreshModels() {
  try {
    const files = await invoke<string[]>('list_models')
    modelFiles.value = files
    if (files.length && !files.includes(selectedModel.value)) selectedModel.value = files[0]!
  } catch (error) {
    addLog(asText(error), 'error')
  }
}

async function setPreview(fps: number, clearImage = true) {
  const previousRate = previewRate.value
  if (clearImage || fps === 0) {
    previewImage.value = ''
    previewNaturalDims.value = null
  }
  previewRate.value = fps
  const revision = ++previewRevision
  const ok = await send({
    cmd: 'preview',
    fps,
    preview: revision,
    raw: !!crosshairSampling.value,
    boxes: showPreviewBoxes.value,
  })
  if (!ok && revision === previewRevision) previewRate.value = previousRate
  return ok
}

function crosshairNumber(event: Event, current: number, min: number, max: number) {
  const input = event.target as HTMLInputElement
  const value = Math.round(input.valueAsNumber)
  const bounded = Number.isFinite(value) ? Math.min(max, Math.max(min, value)) : current
  input.value = String(bounded)
  return bounded
}

function addCrosshairColor(preset: typeof crosshairPresets[number]) {
  const colors = crosshair.value.colors
  if (colors.length >= 8) return
  const id = [1, 2, 3, 4, 5, 6, 7, 8].find(id => !colors.some(color => color.id === id))
  if (id === undefined) return
  colors.push({ ...preset, id, enabled: true, rgb: [...preset.rgb], tolerance: 45 })
}

function crosshairHex(rgb: CrosshairColor['rgb']) {
  return '#' + rgb.map(channel => channel.toString(16).padStart(2, '0')).join('')
}

function editCrosshairColor(color: CrosshairColor, event: Event) {
  const hex = (event.target as HTMLInputElement).value
  color.rgb = [1, 3, 5].map(offset => parseInt(hex.slice(offset, offset + 2), 16)) as CrosshairColor['rgb']
}

async function startCrosshairSample(color: CrosshairColor) {
  if (!ready.value || streamState.value !== 'live') {
    crosshairSampleMessage.value = '连接设备 A 的 NDI 视频后即可取色。'
    return
  }
  crosshairSampleMessage.value = ''
  const previousPreviewRate = previewRate.value
  crosshairSampling.value = { colorId: color.id, request: null, previousPreviewRate }
  const sampling = crosshairSampling.value
  page.value = '总览'
  const ok = await setPreview(previousPreviewRate || preferredPreview.value)
  if (!ok && crosshairSampling.value === sampling) finishCrosshairSample('无法开启 NDI 预览，请重试。')
}

function finishCrosshairSample(message: string, returnToSettings = true) {
  const sampling = crosshairSampling.value
  if (!sampling) return
  crosshairSampling.value = null
  crosshairSampleMessage.value = message
  if (ready.value) void setPreview(sampling.previousPreviewRate)
  if (returnToSettings) page.value = '准星与校准'
}

async function sampleFromPreview(event: MouseEvent) {
  const sampling = crosshairSampling.value
  const image = (event.currentTarget as HTMLButtonElement).querySelector('img')
  if (!sampling || sampling.request !== null || !image?.naturalWidth || !image.naturalHeight) return
  const bounds = image.getBoundingClientRect()
  const scale = Math.min(bounds.width / image.naturalWidth, bounds.height / image.naturalHeight)
  if (!scale) return
  const width = image.naturalWidth * scale, height = image.naturalHeight * scale
  const x = event.detail === 0 ? 0.5 : (event.clientX - bounds.left - (bounds.width - width) / 2) / width
  const y = event.detail === 0 ? 0.5 : (event.clientY - bounds.top - (bounds.height - height) / 2) / height
  if (x < 0 || x > 1 || y < 0 || y > 1) {
    crosshairSampleMessage.value = '请点击视频画面以内取色。'
    return
  }
  sampling.request = ++crosshairSampleId
  crosshairSampleMessage.value = '正在读取原始 NDI 像素…'
  if (!(await send({ cmd: 'sample_pixel', sample: sampling.request, x_norm: x, y_norm: y })) &&
      crosshairSampling.value === sampling) finishCrosshairSample('取色失败，请重试。')
}

async function checkCuda() {
  cudaChecking.value = true
  cudaStatus.value = '正在检查 CUDA 环境'
  if (!(await send({ cmd: 'cuda_check' }))) {
    cudaChecking.value = false
    cudaStatus.value = 'CUDA 自检启动失败，详情见运行日志'
  }
}

async function exportLog() {
  const revision = ++logExportRevision
  logError.value = ''
  const text = logs.value
    .map((entry) => `${entry.at.toISOString()}  ${entry.text}`)
    .join('\n')
  try {
    const path = await invoke<string>('export_log', { text })
    if (revision === logExportRevision) logPath.value = path
  } catch (error) {
    if (revision === logExportRevision) logError.value = asText(error)
  }
}

function clearLogs() {
  logExportRevision++
  logs.value = []
  logPath.value = logError.value = ''
  logFilter.value = 'all'
}

function updateInference(message: Inference) {
  const now = performance.now()
  let fps = inference.value?.fps
  if (recentInference == null) {
    recentInference = { at: now, runs: message.runs }
  } else if (now - recentInference.at >= 1000) {
    fps = ((message.runs - recentInference.runs) * 1000) / (now - recentInference.at)
    recentInference = { at: now, runs: message.runs }
  }
  inference.value = { ...message, fps }
  if (now >= nextHealthLog && message.warm_samples && message.receiver_avg !== undefined) {
    nextHealthLog = now + 10000
    addLog(`${activeEngine.value} · 输入 ${format(stream.value?.fps)} FPS · 推理 ${format(message.inference_fps)} FPS · 接收到坐标 ${format(message.receiver_avg, 2)} / P95 ${format(message.receiver_p95)} / P99 ${format(message.receiver_p99)} ms · 显存 ${gpu.value?.used_mib ?? '—'} MiB · 预览 ${previewRate.value} FPS`)
  }
}

async function monitor(command: MonitorCommand) {
  boxError.value = ''
  try { await invoke('send_monitor', { command }) }
  catch (error) { boxError.value = asText(error) }
}

function waitForStartup(check: () => boolean | string, timeout: number, onTimeout: string, signal?: AbortSignal): Promise<void> {
  if (signal?.aborted) return Promise.reject(new Error('启动已取消。'))
  const result = check()
  if (result === true) return Promise.resolve()
  if (result) return Promise.reject(new Error(result))
  return new Promise((resolve, reject) => {
    const finish = (outcome: boolean | string) => {
      stop()
      window.clearTimeout(timer)
      signal?.removeEventListener('abort', cancel)
      if (outcome === true) resolve()
      else reject(new Error(String(outcome)))
    }
    const stop = watch(check, (outcome) => { if (outcome) finish(outcome) })
    const timer = window.setTimeout(() => finish(onTimeout), timeout)
    const cancel = () => finish('启动已取消。')
    signal?.addEventListener('abort', cancel, { once: true })
  })
}

async function startWork() {
  if (!ready.value || startingWork.value || unloadingModel.value || configBusy.value || workReady.value) return
  inferenceManuallyStopped.value = false
  startingWork.value = true
  startupIssues.value = []
  const workerStopped = () => ready.value ? '' : '推理进程已停止。'

  async function prepareModel() {
    if (activeEngine.value && !modelError.value) return
    if (!loadingModel.value) await loadModel()
    await waitForStartup(() => workerStopped() || !!activeEngine.value ||
      (!loadingModel.value && modelStatus.value), 120000, '模型加载超时，请检查推理设置。')
  }

  async function prepareVideo() {
    if (streamState.value === 'live') return
    if (streamState.value !== 'connecting') {
      if (!discovering.value) await discover()
      await waitForStartup(() => workerStopped() || discoveryError.value || !discovering.value,
        15000, '发现 NDI 视频源超时。')
      const chosen = sourceOptions.value.find((source) => source.name === (startupSource.value || preferredSource.value))
        ?? (!preferredSource.value && !startupSource.value && sourceOptions.value.length === 1 ? sourceOptions.value[0] : undefined)
      if (!chosen) {
        if (!sourceOptions.value.length) throw new Error('没有发现 NDI 视频源。请确认设备 A 正在推流，再点启动。')
        throw new Error('请在下方选择设备 A 的视频源，再点启动。')
      }
      await changeStream(chosen, false)
      startupSource.value = ''
    }
    await waitForStartup(() => workerStopped() || streamState.value === 'live' ||
      (streamState.value === 'error' && streamLabel.value), 15000, '没有收到 NDI 画面，请检查设备 A 的推流。')
  }

  async function prepareBox() {
    const state = () => workerStopped() || boxError.value || (kmBox.value?.halted ? kmBox.value.connection : '')
    if (!kmBox.value?.connected || kmBox.value.halted) {
      if (!boxAddress.value || !boxPort.value || !boxUuid.value) throw new Error('请在设备连接中填写盒子地址、端口和 UUID。')
      kmBox.value = null
      await monitor({ cmd: 'connect', ip: boxAddress.value, port: Number(boxPort.value), uuid: boxUuid.value })
      await waitForStartup(() => state() || (!!kmBox.value?.connected && !kmBox.value.busy),
        7000, 'KMBox 握手超时，请检查网线和盒子设置。')
    }
    if (kmBox.value?.monitoring) return
    await monitor({ cmd: 'monitor', port: Number(monitorPort.value) })
    await waitForStartup(() => state() || (kmBox.value?.monitor === '端口绑定失败' && 'KMBox 监控端口被占用，请关闭其他监控程序。') ||
      (!!kmBox.value?.monitoring && !kmBox.value.busy), 7000, 'KMBox 监控开启超时。')
  }

  try {
    const results = await Promise.allSettled([prepareModel(), prepareVideo(), prepareBox()])
    startupIssues.value = results.flatMap((result) => result.status === 'rejected' ? [asText(result.reason)] : [])
  } finally {
    startingWork.value = false
  }
}

async function openKmBoxAcceptance() {
  boxError.value = ''
  try {
    await invoke('open_kmbox_acceptance')
    kmBox.value = null
    addLog('已打开实体鼠标验收，主程序只读监控已关闭')
  } catch (error) {
    boxError.value = asText(error)
    addLog(`实体鼠标验收 · ${boxError.value}`, 'error')
  }
}

async function applyCalibration() {
  calibrationStatus.value = ''
  calibrationFailed.value = false
  const id = profile.value.id
  const source = preferredSource.value
  const device = boxUuid.value.replace(/[:\-]/g, '').trim().toUpperCase()
  const crop = stream.value ? [stream.value.width, stream.value.height] as [number, number] : undefined
  const desktop = [Number(desktopWidth.value), Number(desktopHeight.value)] as [number, number]
  const siteReady = streamState.value === 'live' && source && crop?.every((side, index) =>
    side > 0 && Number.isInteger(desktop[index]) && desktop[index]! >= side) && /^[0-9A-F]{8}$/.test(device)
  const measured = { observedX: Number(observedX.value), observedY: Number(observedY.value),
    ...(siteReady ? { source, device, desktop, crop } : {}) }
  try {
    const result = await invoke<{ gain_x: number; gain_y: number; invert_x: boolean; invert_y: boolean }>(
      'estimate_calibration', measured)
    const current = profiles.value.find((entry) => entry.id === id)
    if (!current) throw new Error('该校准方案已删除')
    const updated = { ...current, gainX: result.gain_x, gainY: result.gain_y,
      invertX: result.invert_x, invertY: result.invert_y, calibration: measured }
    const next = profiles.value.map((entry) => entry.id === id ? updated : entry)
    localStorage.setItem(profilesKey, JSON.stringify(next))
    profiles.value = next
    calibrationStatus.value = `已保存 ${current.name} 的基准校准 · 实测 X ${measured.observedX} / Y ${measured.observedY} px · 底层比例 X ${format(result.gain_x, 4)} / Y ${format(result.gain_y, 4)}`
    addLog(calibrationStatus.value)
  } catch (error) {
    calibrationFailed.value = true
    calibrationStatus.value = asText(error)
  }
}

function reuseCalibration() {
  const measurement = reusableCalibration.value
  if (!measurement?.desktop) return
  observedX.value = measurement.observedX
  observedY.value = measurement.observedY
  desktopWidth.value = measurement.desktop[0]
  desktopHeight.value = measurement.desktop[1]
  void applyCalibration()
}

function reuseStandbyCalibration() {
  const source = standbyCalibrationSource.value
  if (!source?.calibration || dryRun.value.mode === 'real' || realArming.value) return
  const pending = new Set(uncalibratedStandbyProfiles.value.map(entry => entry.id))
  const { calibration, gainX, gainY, invertX, invertY } = source
  profiles.value = profiles.value.map(entry => pending.has(entry.id)
    ? { ...entry, calibration, gainX, gainY, invertX, invertY } : entry)
  calibrationFailed.value = false
  calibrationStatus.value = `已将 ${source.name} 的校准应用到 ${pending.size} 个待命方案。`
  addLog(calibrationStatus.value)
}

function toggleInstantLock(profile: Profile) {
  if (profile.instantLock && profile.maxStep <= 24) {
    profile.maxStep = 400
  }
}

function profilePayload(entries: Profile[], classes: number[]) {
  return entries.filter((entry) => entry.enabled).map((entry) => ({
    id: entry.id, name: entry.name, mask: entry.mask, toggle: entry.mode === 'toggle',
    event_preview: entry.mode === 'hold' && entry.eventPreview === true,
    enabled_classes: [...classes],
    classes: entry.scope === 'all' ? null : entry.scope === 'single' ? [entry.single] : [...entry.classes],
    priority: entry.priority, confidence: entry.confidence / 100, anchor_x: entry.anchorX, anchor_y: entry.anchorY,
    range_percent: entry.rangePercent,
    gain_x: entry.gainX, gain_y: entry.gainY, invert_x: entry.invertX, invert_y: entry.invertY, max_step: entry.maxStep,
    dead_zone_px: entry.deadZonePx, smooth_half_life_ms: entry.smoothHalfLifeMs,
    switch_confirm_frames: entry.switchConfirmFrames,
    lost_wait_ms: entry.lostWaitMs, dynamic_range_percent: entry.dynamicRange, mask_axes: entry.maskAxes,
    use_crosshair_check: entry.useCrosshairCheck,
    instant_lock: entry.instantLock, snap_cooldown_ms: entry.snapCooldownMs,
    per_class: Object.fromEntries(Object.entries(entry.classRules).map(([id, rule]) => [id, {
      threshold: (rule.threshold === '' ? entry.confidence : rule.threshold) / 100,
      priority: rule.priority, anchor: rule.anchor,
    }])),
    dead_zone_axes: entry.deadZoneAxes, max_speed: entry.maxSpeed, acceleration: entry.acceleration,
    tracking_gain: entry.trackingGain,
    motion: { algorithm: entry.motion.algorithm, derivative_ms: entry.motion.derivativeMs,
      prediction_ms: entry.motion.predictionMs, slow_radius_px: entry.motion.slowRadiusPx, adaptive: entry.motion.adaptive,
      acquisition_gain: entry.motion.acquisitionGain, transition_px: entry.motion.transitionPx },
    reference_x: entry.referenceX, reference_y: entry.referenceY,
    calibration_site: entry.calibration?.desktop && entry.calibration.crop
      ? { source: entry.calibration.source, device: entry.calibration.device,
          desktop: entry.calibration.desktop, crop: entry.calibration.crop,
          observed: [entry.calibration.observedX, entry.calibration.observedY] } : undefined,
  }))
}

function syncProfiles() {
  const configs = profilePayload(profiles.value, enabledClasses.value)
  profileSync = profileSync.then(async () => {
    try {
      await invoke('configure_gate', { profiles: configs })
      profileError.value = ''
      return true
    } catch (error) {
      profileError.value = asText(error)
      return false
    }
  })
  return profileSync
}

function snapshotConfiguration(): Backup {
  return makeBackup(profiles.value, enabledClasses.value, selection.value, {
    boxAddress: boxAddress.value, boxPort: boxPort.value, boxUuid: boxUuid.value, monitorPort: monitorPort.value,
    engine: requestedEngine.value, model: selectedModel.value, source: preferredSource.value, preview: preferredPreview.value,
    showRange: showPreviewRange.value, showBoxes: showPreviewBoxes.value,
    crosshair: crosshair.value,
  })
}

function exportConfiguration() {
  configFailed.value = false
  const blob = new Blob([JSON.stringify(snapshotConfiguration(), null, 2)], { type: 'application/json' })
  const url = URL.createObjectURL(blob)
  const link = document.createElement('a')
  link.href = url
  link.download = 'ndi-vision-v18-configuration.json'
  link.click()
  window.setTimeout(() => URL.revokeObjectURL(url), 1500)
  configStatus.value = '已请求保存配置文件'
}

async function applyConfiguration(serialized: string) {
  const backup = parseBackup(serialized)
  await invoke('validate_profile_backup', { profiles: profilePayload(backup.profiles, backup.enabledClasses) })
  await profileSync
  controlsRevision++
  await invoke('stop_gate')
  const existing = snapshotConfiguration()
  const previous = JSON.stringify(existing)
  const { preferences: next } = backup
  if (kmBox.value?.connected && (
    next.boxAddress !== existing.preferences.boxAddress || next.boxPort !== existing.preferences.boxPort ||
    next.boxUuid !== existing.preferences.boxUuid || next.monitorPort !== existing.preferences.monitorPort)) {
    await invoke('send_monitor', { command: { cmd: 'disconnect' } })
  }
  if (streamState.value !== 'idle' && next.source !== existing.preferences.source) await changeStream(null)
  localStorage.setItem('vision-v17-previous-backup', previous)
  previousBackup.value = JSON.parse(previous)
  profiles.value = backup.profiles
  enabledClasses.value = backup.enabledClasses
  selection.value = backup.selection
  boxAddress.value = next.boxAddress
  boxPort.value = next.boxPort
  boxUuid.value = next.boxUuid
  monitorPort.value = next.monitorPort
  requestedEngine.value = next.engine
  selectedModel.value = next.model
  preferredSource.value = next.source
  preferredPreview.value = next.preview
  showPreviewRange.value = next.showRange ?? true
  showPreviewBoxes.value = next.showBoxes ?? true
  crosshair.value = next.crosshair
  await nextTick()
  if (ready.value && !(await syncProfiles())) throw new Error(profileError.value)
}

async function changeConfiguration(read: () => Promise<string>, success: string) {
  if (configBusy.value) return
  configBusy.value = true
  configFailed.value = false
  try {
    await applyConfiguration(await read())
    configStatus.value = success
    addLog(success)
  } catch (error) {
    configFailed.value = true
    configStatus.value = asText(error)
  } finally { configBusy.value = false }
}

function importConfiguration(event: Event) {
  const input = event.target as HTMLInputElement
  const file = input.files?.[0]
  input.value = ''
  if (!file) return
  return changeConfiguration(async () => {
    if (file.size > 1024 * 1024) throw new Error('配置文件超出 1 MB')
    return file.text()
  }, '已导入配置，真实跟随需要重新武装')
}

async function setDryRun(enabled: boolean) {
  if (enabled && (configBusy.value || startingWork.value || unloadingModel.value)) return false
  if (!enabled) pendingRealStart?.abort()
  const revision = ++controlsRevision
  dryError.value = ''
  try {
    if (!isTauri()) throw new Error('桌面环境不可用')
    if (!enabled) await invoke('stop_gate')
    else if (await profileSync && revision === controlsRevision) await invoke('arm_gate')
    return true
  } catch (error) {
    dryError.value = asText(error)
    addLog(`Dry Run · ${dryError.value}`, 'error')
    return false
  }
}

function showStopFeedback(text: string, tone: 'info' | 'warn' | 'error' = 'info') {
  window.clearTimeout(stopFeedbackTimer)
  stopFeedback.value = { text, tone }
  stopFeedbackTimer = window.setTimeout(() => { stopFeedback.value = null }, 4000)
}

async function stopFollowing() {
  if (!canStopFollowing.value) return
  const real = dryRun.value.mode === 'real'
  const starting = realArming.value
  stoppingFollowing.value = true
  const stopped = await setDryRun(false)
  stoppingFollowing.value = false
  if (!stopped) {
    showStopFeedback(`停止跟随失败 · ${dryError.value}`, 'error')
  } else if (xyRecoveryPending.value) {
    showStopFeedback('已停止跟随，物理 X/Y 恢复待确认，请重连原 KMBox。', 'warn')
  } else if (real && ['masking', 'masked', 'restoring'].includes(kmBox.value?.xy_status ?? '')) {
    waitingForAxes.value = true
    showStopFeedback('已停止真实跟随，正在确认解除物理 X/Y 屏蔽。', 'warn')
  } else {
    showStopFeedback(real ? '已停止真实跟随' : starting ? '已取消真实跟随启动' : '已停止模拟测试')
  }
}

watch([() => kmBox.value?.xy_status, xyRecoveryPending], ([status, needsRecovery]) => {
  if (!waitingForAxes.value) return
  if (status === 'restored' || needsRecovery) {
    waitingForAxes.value = false
    if (needsRecovery) showStopFeedback('物理 X/Y 恢复待确认，请重连原 KMBox。', 'warn')
    else showStopFeedback('已停止真实跟随，物理 X/Y 屏蔽已解除。')
  }
})

async function armReal() {
  if (!ready.value || realArming.value || configBusy.value || startingWork.value || unloadingModel.value ||
      stoppingFollowing.value || restoringAxes.value || realStartBlocked.value || dryRun.value.mode === 'real') return
  inferenceManuallyStopped.value = false
  realArming.value = true
  const revision = ++controlsRevision
  const request = new AbortController()
  const unionMask = realStandbyProfiles.value.reduce((mask, entry) => mask | entry.mask, 0)
  pendingRealStart = request
  dryError.value = ''
  try {
    if (!(await profileSync) || revision !== controlsRevision || request.signal.aborted) return
    if (!workReady.value) await startWork()
    if (revision !== controlsRevision || request.signal.aborted) return
    if (!workReady.value) {
      page.value = '总览'
      if (!startupIssues.value.length) startupIssues.value = ['视频、模型或 KMBox 监控尚未就绪。']
      return
    }
    const lostConnection = () => !workReady.value && '设备连接已中断，请重新开始。'
    await waitForStartup(() => lostConnection() || !!inference.value?.runs,
      10000, '没有收到推理结果，请检查 NDI 画面和模型。', request.signal)
    if (realStartBlocked.value) throw new Error(realStartBlocked.value)
    const freshRelease = () => {
      const current = kmBox.value
      if (!current?.report_at_ms || !current.reports || current.buttons < 0 || (current.buttons & unionMask) !== 0 || current.age_ms < 0) return false
      const elapsed = Date.now() - current.report_at_ms
      return elapsed >= 0 && elapsed <= 1200 && current.age_ms <= 1200
    }
    waitingForRelease.value = !freshRelease()
    await waitForStartup(() => lostConnection() || freshRelease(),
      10000, '没有收到新鲜的松键报文。请松开全部待命热键，可轻动设备 A 的鼠标，再点开始。', request.signal)
    waitingForRelease.value = false
    if (!request.signal.aborted && revision === controlsRevision) {
      await invoke('arm_real_tracking')
    }
  } catch (error) {
    if (!request.signal.aborted) {
      dryError.value = asText(error)
      addLog(`真实跟随 · ${dryError.value}`, 'error')
    }
  } finally {
    pendingRealStart = null
    waitingForRelease.value = false
    realArming.value = false
  }
}

function startRealFromOverview() {
  page.value = '总览'
  void armReal()
}

function pressKey(index: number, checked: boolean) {
  profile.value.mask = checked ? profile.value.mask | (1 << index) : profile.value.mask & ~(1 << index)
  if ((profile.value.mask & 3) === 3) profile.value.mode = 'hold'
}

function addProfile() {
  const id = Math.max(...profiles.value.map((entry) => entry.id)) + 1
  profiles.value.push({ ...newProfile(id), enabled: false, mask: 0 })
  selection.value = id
}

function deleteProfile() {
  if (profiles.value.length < 2) return
  profiles.value = profiles.value.filter((entry) => entry.id !== selection.value)
  selection.value = profiles.value[0]!.id
}

function readEvent(message: WorkerEvent) {
  switch (message.kind) {
    case 'ready': {
      const reported = message.providers ?? ['CUDA', 'CPU']
      providers.value = engineOptions.filter((engine) => reported.includes(engine))
      if (!providers.value.includes(requestedEngine.value)) addLog(`当前环境未报告 ${requestedEngine.value}，请检查运行库或切换引擎`, 'error')
      workerState.value = 'ready'
      previewFrames.value = message.preview_frames ?? 0
      addLog('推理进程已启动，预览关闭')
      void syncProfiles()
      void refreshModels()
      void invoke('report_frontend_ready')
      if (startOnOpen.value && !inferenceManuallyStopped.value) void startWork()
      break
    }
    case 'worker_exit':
      workerState.value = 'failed'
      if (crosshairSampling.value) finishCrosshairSample('推理进程已退出，无法取色。')
      workerError.value = '推理进程已退出。请查看日志后重启进程。'
      loadingModel.value = unloadingModel.value = modelError.value = discovering.value = cudaChecking.value = false
      activeEngine.value = ''
      backend.value = null
      modelStatus.value = inferenceManuallyStopped.value ? '推理已关闭（模型未加载）' : '模型未加载'
      resetStreams()
      addLog(workerError.value, 'error')
      break
    case 'sources':
      discovering.value = false
      if (message.error) {
        discoveryError.value = message.error
        addLog(message.error, 'error')
        if (streamState.value === 'idle') streamLabel.value = 'NDI 发现失败，详情见运行日志'
        break
      }
      sourceOptions.value = message.sources.map(([name, url], index) => ({
        name, url, key: String(index),
      }))
      sourceSelection.value = (sourceOptions.value.find((source) => source.name === preferredSource.value) ??
        sourceOptions.value[0])?.key ?? ''
      addLog(`发现 ${sourceOptions.value.length} 个 NDI 源`)
      if (!sourceOptions.value.length && streamState.value === 'idle') streamLabel.value = '未发现 NDI 源'
      break
    case 'stream_state':
      if (message.source !== sourceRevision) break
      if (message.state === 'lost') {
        streamState.value = 'lost'
        streamLabel.value = `NDI 断流 · ${message.gap_ms} ms 内未收到新帧`
        inference.value = null
        recentInference = null
        previewImage.value = ''
        previewNaturalDims.value = null
      } else {
        streamState.value = 'live'
        streamLabel.value = message.state === 'resumed' ? 'NDI 已恢复' : 'NDI 接收中'
      }
      addLog(streamLabel.value)
      break
    case 'stream':
      if (message.source !== sourceRevision) break
      if (message.error) {
        streamState.value = 'error'
        streamLabel.value = message.error
        inference.value = null
        recentInference = null
        previewImage.value = ''
        previewNaturalDims.value = null
        addLog(message.error, 'error')
        break
      }
      stream.value = message
      previewFrames.value = message.preview_frames ?? previewFrames.value
      break
    case 'model_loading':
      if (message.model === modelRevision) modelStatus.value = message.status ?? '正在初始化推理引擎'
      break
    case 'model':
      if (message.model !== modelRevision) break
      loadingModel.value = false
      if (message.unloaded) {
        unloadingModel.value = modelError.value = false
        activeEngine.value = ''
        backend.value = inference.value = recentInference = null
        modelStatus.value = '推理已关闭（模型未加载）'
        addLog(modelStatus.value)
        break
      }
      modelError.value = !!message.error || !message.provider
      activeEngine.value = message.error ? '' : message.provider ?? ''
      backend.value = message.backend ?? null
      modelStatus.value = message.error
        ? `${message.requested ?? requestedEngine.value} · ${message.error}`
        : `${activeEngine.value} · ${message.metadata}`
      const prefix = message.error ? (message.phase === 'inference' ? '推理计算异常 · ' : '模型加载异常 · ') : ''
      addLog(prefix + modelStatus.value, message.error ? 'error' : 'info')
      if (message.backend) {
        addLog(`${activeEngine.value} ${message.backend.version ?? ''} · ${message.backend.precision ?? ''}` +
          (message.backend.cache ? ` · 引擎缓存 ${message.backend.cache}` : ''))
        for (const attempt of message.backend.previous_attempts ?? []) addLog(`${attempt.provider} 失败 · ${attempt.error}`, 'error')
      }
      if (!activeEngine.value) {
        inference.value = null
        recentInference = null
      }
      break
    case 'inference':
      if (!unloadingModel.value && message.source === sourceRevision && message.model === modelRevision && streamState.value === 'live') {
        updateInference(message)
      }
      break
    case 'preview_state':
      if (message.preview !== previewRevision) break
      previewRate.value = message.fps
      previewFrames.value = message.frames
      if (message.error) {
        addLog(message.error, 'error')
        if (crosshairSampling.value) finishCrosshairSample(message.error)
      }
      if (message.fps !== lastPreviewRateLogged) {
        lastPreviewRateLogged = message.fps
        addLog(message.fps ? `预览开启 · 上限 ${message.fps} FPS` : '预览关闭')
      }
      break
    case 'preview':
      if (previewRate.value && message.source === sourceRevision &&
          message.preview === previewRevision && streamState.value === 'live') {
        previewImage.value = `data:image/jpeg;base64,${message.image}`
      }
      break
    case 'cuda_check':
      cudaChecking.value = false
      cudaStatus.value = message.status
      addLog(message.status)
      for (const line of message.details ?? []) addLog(line)
      break
    case 'gpu':
      gpu.value = message
      break
    case 'kmbox':
      kmBox.value = message
      if (message.xy_status === 'restored') xyRecoveryPending.value = false
      if (message.xy_status === 'recovery_pending') xyRecoveryPending.value = true
      break
    case 'rate_dip': {
      const phase = message.duration_ms === null ? '下降' : `恢复 · 持续约 ${format(message.duration_ms / 1000, 2)} s`
      const target = message.target_sequence === null ? '无有效目标' :
        `目标帧 ${message.target_sequence} · 更新于 ${new Date(message.target_updated_at_ms ?? 0).toLocaleTimeString('zh-CN', { hour12: false })} · ${message.target_age_ms} ms 前`
      const category = message.metric === 'input' ? 'NDI 输入波动' : '推理吞吐波动'
      const operation = deviceAOperation.value ? ' · 设备 A 人工操作时段' : ''
      addLog(`${category} · FPS ${phase} · ${format(message.fps)} FPS（阈值 ${format(message.threshold)}） · 视频帧龄 ${message.frame_age_ms ?? '—'} ms · 待处理 原帧 ${message.raw_pending ?? '—'} / 已预处理 ${message.prepared_pending ?? '—'} · ${target}${operation}`)
      break
    }
    case 'kmbox_error':
      boxError.value = message.error
      addLog(message.error, 'error')
      break
    case 'kmbox_exit':
      kmBox.value = null
      xyRecoveryPending.value ||= message.recovery_pending === true
      boxError.value = xyRecoveryPending.value ? 'KMBox 监控进程已退出，物理 X/Y 恢复待确认' : 'KMBox 监控进程已退出'
      addLog(boxError.value, 'error')
      break
    case 'move_receipt':
      addLog(`KMBox #${message.id} · 锁定 ${message.target} · 类别 ${message.class} · dx/dy (${message.dx}, ${message.dy}) · ${message.status} · 队列 ${format(message.queue_ms, 2)} ms · 交换 ${message.exchange_ms} ms · 收帧到结果 ${message.receiver_ms} ms`,
        message.status === 'acknowledged' ? 'info' : 'error')
      break
    case 'crosshair_sample': {
      const sampling = crosshairSampling.value
      if (!sampling || sampling.request !== message.sample) break
      const color = crosshair.value.colors.find(item => item.id === sampling.colorId)
      if (color && message.rgb && !message.error) color.rgb = message.rgb
      finishCrosshairSample(message.error ?? (color && message.rgb
        ? `已取色 RGB ${message.rgb.join('、')}` : '取色失败，请重试。'))
      break
    }
    case 'dry_run': {
      const previous = dryRun.value
      dryRun.value = message
      const stop = message.last_stop
      const observation = message.observation
      const ages = observation ? ` · 按键报文龄 ${observation.button_age_ms ?? '—'} ms` +
        ` · NDI 帧龄 ${observation.video_age_ms ?? '—'} ms · 推理帧龄 ${observation.inference_age_ms ?? '—'} ms` : ''
      const keys = observation ? ` · 五键掩码 ${observation.button_mask ?? '未知'} · 物理报文 #${observation.button_report ?? '—'}` : ''
      if (stop && stop.id !== previous.last_stop?.id) {
        const mode = stop.mode === 'real' ? '真实跟随' : 'Dry Run'
        addLog(`${mode} · ${stateNames[message.state]} · ${stop.reason} · 停止前 ${stateNames[stop.previous_state]}` +
          ` · NDI 帧龄 ${stop.video_age_ms ?? '—'} ms · 推理帧龄 ${stop.inference_age_ms ?? '—'} ms（上限 ${stop.age_limit_ms} ms）` +
          ` · 帧 ${stop.frame_sequence ?? '—'} · Track ID ${stop.track_id ?? '—'} · 按键报文龄 ${stop.button_age_ms ?? '—'} ms` +
          ` · ${stop.cleared_pending ? '已清除待发送位移' : '队列为空'}`, message.state === 'Fault' ? 'error' : 'info', new Date(stop.at_ms))
      } else if (previous.state !== message.state || previous.profile_id !== message.profile_id) {
        addLog(`${message.mode === 'real' ? '真实跟随' : 'Dry Run'} · ${stateNames[message.state]} · ${message.reason}` +
          (message.profile_name ? ` · ${message.profile_name}` : '') + keys + ages +
          (previous.candidate && !message.candidate ? ' · 候选和队列已清空' : ''),
          message.state === 'Fault' ? 'error' : 'info', observation ? new Date(observation.at_ms) : undefined)
      } else if (holdDiagnostics && message.armed && observation?.button_mask != null &&
          previous.observation?.button_mask !== observation.button_mask) {
        addLog(`Dry Run · ${message.active ? '热键满足' : '热键未触发'}${keys}${ages}`,
          'info', new Date(observation.at_ms))
      }
      if (message.event_hold_age_ms != null && previous.event_hold_age_ms == null) addLog('Dry Run · 按上次按键事件保持候选，等待松键报文')
      if (message.candidate && (performance.now() >= nextCandidateLog || !previous.candidate ||
          previous.profile_id !== message.profile_id || previous.candidate.lock_id !== message.candidate.lock_id ||
          previous.candidate.track_id !== message.candidate.track_id ||
          previous.candidate.control_phase !== message.candidate.control_phase)) {
        const item = message.candidate
        const phase = item.control_phase === 'acquisition' ? '快速吸附' : item.control_phase === 'tracking' ? '平滑跟随' : 'Dry Run'
        addLog(`${phase} · ${message.profile_name} (#${item.profile_id}) · 帧 ${item.sequence} · Track ID ${item.track_id} · 类别 ${item.class} · 置信度 ${format(item.score * 100)}% · ${item.selection_reason} · 锁定点 (${item.anchor.map((v) => format(v)).join(', ')}) · 参考点 (${item.reference.map((v) => format(v)).join(', ')}) · 偏差 (${item.offset.map((v) => format(v)).join(', ')}) · 换算比例 X/Y ${item.signed_scale.map(v => format(v, 6)).join(' / ')} · 限速前 dx/dy (${item.relative.join(', ')}) · 选取 ${format(item.selection_ms, 3)} / 位移 ${format(item.movement_ms, 3)} ms · 收帧到候选 ${item.latency_ms} ms${keys}${ages}`,
          'info', observation ? new Date(observation.at_ms) : undefined)
        nextCandidateLog = performance.now() + 1000
      }
      break
    }
    case 'log':
      addLog(message.text)
      break
  }
}

watch(() => [profile.value.id, profile.value.calibration] as const, ([, measurement]) => {
  observedX.value = measurement?.observedX ?? ''
  observedY.value = measurement?.observedY ?? ''
  desktopWidth.value = measurement?.desktop?.[0] ?? ''
  desktopHeight.value = measurement?.desktop?.[1] ?? ''
}, { immediate: true })

watch([profiles, enabledClasses], () => {
  pendingRealStart?.abort()
  controlsRevision++
  if (dryRun.value.armed) void invoke('stop_gate').catch((error) => { dryError.value = asText(error) })
  localStorage.setItem(profilesKey, JSON.stringify(profiles.value))
  localStorage.setItem('vision-v11-enabled-classes', JSON.stringify(enabledClasses.value))
  if (ready.value && !configBusy.value) void syncProfiles()
}, { deep: true })

watch(selection, (id) => {
  localStorage.setItem('vision-v17-selection', JSON.stringify(id))
})
watch(page, (current) => {
  if (current !== '总览' && crosshairSampling.value) finishCrosshairSample('', false)
})
watch(streamState, (state) => {
  if (state !== 'live' && crosshairSampling.value) finishCrosshairSample('当前无可用 NDI 视频帧')
})
watch([ready, () => JSON.stringify(crosshairCommand.value)], ([online, serialized]) => {
  if (!online) return
  const command = crosshairCommand.value
  const workerSession = session
  crosshairSync = crosshairSync.then(async () => {
    if (!ready.value || session !== workerSession || JSON.stringify(crosshairCommand.value) !== serialized) return
    const ok = await send(command)
    crosshairSyncError.value = !ok
  })
})
watch(startOnOpen, (enabled) => localStorage.setItem('vision-start-on-open', JSON.stringify(enabled)))

watch([boxAddress, boxPort, boxUuid, monitorPort, requestedEngine, selectedModel, preferredSource, preferredPreview, showPreviewRange, showPreviewBoxes, crosshair], () => {
  localStorage.setItem(preferencesKey, JSON.stringify(snapshotConfiguration().preferences))
}, { deep: true })
watch(preferredPreview, (fps) => { if (previewRate.value) void setPreview(fps) })
watch(showPreviewBoxes, () => {
  if (ready.value && previewRate.value > 0 && !crosshairSampling.value) {
    void setPreview(previewRate.value, false)
  }
})

onMounted(() => { void launch() })
onUnmounted(() => {
  pendingRealStart?.abort()
  window.clearTimeout(stopFeedbackTimer)
})
</script>

<template>
  <header class="topbar">
    <div class="brand">
      <span class="brand-mark" aria-hidden="true"></span>
      <span>NDI Vision Control</span>
      <span class="version-tag">{{ holdDiagnostics ? 'KMBox 长按专项' : 'V1.8' }}</span>
    </div>
    <div class="top-actions">
      <div class="health-strip" role="group" aria-label="系统实时状态">
        <button type="button" class="health-pill" @click="page = '设备与推理'">
          <span class="dot" :class="ndiHealth.tone"></span>
          <span>NDI</span>
          <strong>{{ ndiHealth.text }}</strong>
        </button>
        <button type="button" class="health-pill" @click="page = '设备与推理'">
          <span class="dot" :class="engineHealth.tone"></span>
          <span>推理</span>
          <strong>{{ engineHealth.text }}</strong>
        </button>
        <button type="button" class="health-pill" @click="page = '设备与推理'">
          <span class="dot" :class="kmboxHealth.tone"></span>
          <span>KMBox</span>
          <strong>{{ kmboxHealth.text }}</strong>
        </button>
      </div>
      <span class="pill" :class="followingStatus.tone" role="status">{{ followingStatus.text }}</span>
      <button class="button compact danger" type="button" :disabled="!canStopFollowing"
        :title="canStopFollowing ? '停止跟随并解除物理轴屏蔽' : followingStatus.text"
        @click="stopFollowing">{{ stopFollowingLabel }}</button>
    </div>
    <p v-if="stopFeedback" class="stop-feedback" :class="stopFeedback.tone"
      :role="stopFeedback.tone === 'error' ? 'alert' : 'status'">{{ stopFeedback.text }}</p>
  </header>

  <div class="shell">
    <nav class="navigation" aria-label="主导航">
      <div class="nav-caption">工作区</div>
      <button v-for="item in pages" :key="item" type="button" :class="{ selected: page === item }"
        :aria-current="page === item ? 'page' : undefined" @click="page = item">
        <span>{{ item }}</span>
        <span v-if="item === '运行日志' && errorLogCount" class="nav-count">{{ errorLogCount }}</span>
      </button>
    </nav>

    <main class="workspace">
      <div class="page-head">
        <div class="page-head-titles">
          <h1>{{ page }}</h1>
          <p class="page-subtitle">{{ pageDescriptions[page] }}</p>
        </div>
        <div class="page-head-meta">
          <span class="pill" :class="ready ? 'ok' : workerState === 'starting' ? 'warn' : 'bad'">
            {{ ready ? (workReady ? '设备 B 就绪' : '推理进程在线') : workerState === 'starting' ? '正在启动进程' : '进程不可用' }}
          </span>
          <span v-if="page === '方案配置'" class="pill ok">编辑中 · {{ profile.name }}</span>
          <span v-if="page === '准星与校准'" class="pill" :class="crosshair.enabled ? 'ok' : 'idle'">
            准星 · {{ crosshairStatus }}
          </span>
        </div>
      </div>

      <div v-if="workerError" class="alert-bar" role="alert">
        <span>{{ workerError }}</span>
        <button class="button compact" type="button" @click="launch">重启进程</button>
      </div>

      <!-- ==================== 总览 ==================== -->
      <div v-if="page === '总览'" class="overview-stack">
        <section class="hero-bar" :class="{ 'ready-border': workReady }" aria-label="快捷启动与运行模式">
          <div class="hero-info">
            <div class="hero-title-row">
              <h2>{{ startingWork ? '正在启动设备与模型…' : dryRun.mode === 'real' ? '真实跟随运行中（会移动设备 A 鼠标）' : dryRun.armed ? '模拟测试运行中（只算坐标不移鼠标）' : workReady ? '视频、推理与盒子监控已就绪' : '一键启动工作环境' }}</h2>
              <span class="pill" :class="dryRunTone">{{ stateNames[dryRun.state] }}</span>
            </div>
            <p class="status">{{ workReady ? (holdDiagnostics ? '可启用模拟测试查看候选位移。' : '可直接开启「真实跟随」，或先用「模拟测试」验证瞄准框与方向。') : '自动连接已保存 NDI 源、加载模型并开启 KMBox 监控。' }}</p>
            <div v-if="!holdDiagnostics && dryRun.mode !== 'real' && realStartBlocked" class="alert-bar warn" role="status">
              <span>{{ realStartBlocked }}</span>
              <div class="button-group">
                <button v-if="standbyCalibrationSource" type="button" class="button compact" @click="reuseStandbyCalibration">一键沿用校准</button>
                <button type="button" class="button compact" @click="page = uncalibratedStandbyProfiles.length ? '准星与校准' : '方案配置'">前往配置</button>
              </div>
            </div>
            <p v-if="!holdDiagnostics && enabledToggleProfiles.length" class="hint">注：已启用的「按一下切换」方案仅用于模拟测试，不会触发真实鼠标移动。</p>
            <div v-if="startupIssues.length" aria-live="polite">
              <p v-for="issue in startupIssues" :key="issue" class="status fault">{{ issue }}</p>
            </div>
            <label v-if="!startingWork && streamState !== 'live' && sourceOptions.length && startupIssues.length" class="field-narrow">
              手动指定设备 A 视频源
              <select v-model="startupSource">
                <option value="">使用已保存的视频源</option>
                <option v-for="source in sourceOptions" :key="source.key" :value="source.name">{{ source.name }}</option>
              </select>
            </label>
          </div>

          <div class="hero-actions">
            <div class="hero-buttons">
              <button v-if="!holdDiagnostics && !realArming" class="button primary" type="button"
                :disabled="!ready || startingWork || configBusy || !!realStartBlocked || dryRun.mode === 'real'"
                @click="startRealFromOverview">{{ dryRun.mode === 'real' ? '真实跟随已开启' : '开始真实跟随' }}</button>
              <button class="button" type="button"
                :disabled="!workReady || startingWork || dryRun.armed || dryRun.mode === 'real'"
                @click="setDryRun(true)">模拟测试（只算不移）</button>
              <button v-if="!workReady" class="button" type="button"
                :disabled="!ready || startingWork || configBusy" @click="startWork">
                {{ startingWork ? '正在启动…' : '仅启动设备' }}
              </button>
              <button class="button danger" type="button"
                :disabled="!canStopFollowing" @click="stopFollowing">{{ stopFollowingLabel }}</button>
            </div>
            <label class="inline-check"><input v-model="startOnOpen" type="checkbox" />打开软件时自动启动推理和监控</label>
          </div>
        </section>

        <div class="cockpit-grid">
          <div class="cockpit-left">
            <section class="card">
              <div class="preview-toolbar">
                <h2>NDI 实时画面</h2>
                <button v-if="streamState === 'live' && !crosshairSampling" class="button compact" type="button" @click="page = '准星与校准'">准星取色与校准</button>
                <button class="button compact" type="button" :disabled="!ready" :aria-pressed="previewRate > 0"
                  @click="setPreview(previewRate ? 0 : preferredPreview)">{{ previewRate ? '关闭预览' : '开启预览' }}</button>
                <select id="preview-rate" v-model.number="preferredPreview" aria-label="预览帧率上限">
                  <option v-for="rate in previewRates" :key="rate" :value="rate">{{ rate }} FPS</option>
                </select>
              </div>
              <div class="preview-overlay-bar" role="group" aria-label="NDI 预览叠加开关">
                <label class="key-chip compact-chip" :class="{ down: showPreviewRange }"
                  title="启用后，按住方案热键时在 NDI 预览画面上绘制当前有效识别范围">
                  <input v-model="showPreviewRange" type="checkbox" />显示跟踪范围
                </label>
                <label class="key-chip compact-chip" :class="{ down: showPreviewBoxes }"
                  title="在 NDI 预览画面上绘制识别框以及类别和置信度">
                  <input v-model="showPreviewBoxes" type="checkbox" />显示预测框
                </label>
                <span class="hint preview-overlay-hint">
                  <template v-if="crosshairSampling">取色中（已临时显示原始画面）</template>
                  <template v-else-if="previewRangeOverlay">{{ previewRangeOverlay.profileName }} · 范围显示中</template>
                  <template v-else-if="showPreviewRange">按住热键时显示跟踪范围</template>
                  <template v-else-if="!showPreviewBoxes">仅显示原始 NDI 画面</template>
                  <template v-else>已显示识别框与类别/置信度</template>
                </span>
              </div>
              <div v-if="crosshairSampling" class="sampling-banner" role="status">
                <span>{{ crosshairSampleMessage || '请在下方 NDI 画面中直接点击准星像素（无框无叠加原始帧）。' }}</span>
                <button type="button" class="button compact" @click="finishCrosshairSample('')">取消取色</button>
              </div>
              <div class="video-surface">
                <div v-if="previewImage" class="preview-stage" :style="previewStageStyle">
                  <button v-if="crosshairSampling" class="color-sample-surface" type="button"
                    :disabled="crosshairSampling.request !== null" aria-label="从 NDI 画面取色，键盘激活时取画面中心"
                    @click="sampleFromPreview">
                    <img :src="previewImage" alt="原始 NDI 画面预览" @load="onPreviewImageLoad" />
                  </button>
                  <img v-else :src="previewImage" alt="当前 NDI 推理预览" @load="onPreviewImageLoad" />
                  <svg v-if="previewRangeOverlay" class="preview-range-overlay" :class="{ paused: previewRangeOverlay.paused }"
                    :viewBox="`0 0 ${previewRangeOverlay.width} ${previewRangeOverlay.height}`"
                    preserveAspectRatio="none" aria-hidden="true">
                    <circle v-if="previewRangeOverlay.maxRadius" class="preview-range-max"
                      :cx="previewRangeOverlay.cx" :cy="previewRangeOverlay.cy" :r="previewRangeOverlay.maxRadius" />
                    <circle class="preview-range-ring"
                      :cx="previewRangeOverlay.cx" :cy="previewRangeOverlay.cy" :r="previewRangeOverlay.radius" />
                    <line class="preview-range-cross"
                      :x1="previewRangeOverlay.cx - previewRangeOverlay.crossHalf" :y1="previewRangeOverlay.cy"
                      :x2="previewRangeOverlay.cx + previewRangeOverlay.crossHalf" :y2="previewRangeOverlay.cy" />
                    <line class="preview-range-cross"
                      :x1="previewRangeOverlay.cx" :y1="previewRangeOverlay.cy - previewRangeOverlay.crossHalf"
                      :x2="previewRangeOverlay.cx" :y2="previewRangeOverlay.cy + previewRangeOverlay.crossHalf" />
                    <circle v-if="previewRangeOverlay.anchor" class="preview-range-anchor"
                      :cx="previewRangeOverlay.anchor[0]" :cy="previewRangeOverlay.anchor[1]" :r="previewRangeOverlay.anchorRadius" />
                  </svg>
                  <span v-if="previewRangeOverlay" class="preview-range-badge" :class="{ paused: previewRangeOverlay.paused }">
                    {{ previewRangeOverlay.profileName }} · 半径 {{ Math.round(previewRangeOverlay.radius) }} px{{ previewRangeOverlay.paused ? '（准星暂停）' : '' }}
                  </span>
                </div>
                <p v-else>{{ previewRate ? '等待预览画面…' : '预览已关闭（右上角可开启实时监控，不开启也不影响后台推理）' }}</p>
              </div>
              <dl class="metrics-grid">
                <div><dt>裁剪分辨率</dt><dd>{{ resolution }}</dd></div>
                <div><dt>NDI 输入帧率</dt><dd>{{ format(stream?.fps) }} <span>FPS</span></dd></div>
                <div><dt>SDK 丢帧</dt><dd>{{ stream?.dropped ?? '—' }}</dd></div>
                <div><dt>预览输出</dt><dd>{{ previewFrames }} <span>帧</span></dd></div>
              </dl>
            </section>
          </div>

          <div class="cockpit-right">
            <section class="card">
              <div class="card-head">
                <h2>{{ holdDiagnostics ? '模拟测试状态' : dryRun.mode === 'real' ? '真实跟随状态' : '模拟与实时跟随状态' }}</h2>
                <span class="pill" :class="dryRun.mode === 'real' ? 'ok' : 'idle'">{{ dryRun.mode === 'real' ? '真实移鼠' : '模拟只算不移' }}</span>
              </div>

              <div class="telemetry-hero">
                <div class="telemetry-hero-top">
                  <span class="status" :class="{ fault: dryRun.state === 'Fault' }">{{ waitingForRelease ? '请先松开全部待命热键，必要时轻动设备 A 鼠标…' : dryRun.reason }}</span>
                  <span v-if="candidate?.control_phase" class="pill ok">
                    {{ candidate.control_phase === 'acquisition' ? '远距快速拉枪' : '近距平滑跟枪' }}
                  </span>
                </div>
                <div class="readout">{{ candidate ? candidate.relative.join(' , ') : '—' }} <small>dx / dy 位移</small></div>
                <div class="status">
                  {{ dryRun.profile_name || '等待按下启用热键' }}
                  <template v-if="candidate"> · 类别 {{ candidate.class }} · 把握度 {{ format(candidate.score * 100) }}% · 目标 #{{ candidate.track_id }}</template>
                </div>
                <p v-if="xyStatus" class="status" :class="{ fault: xyRecoveryPending }" role="status">{{ xyStatus }}</p>
                <p class="status">准星防误锁 · {{ crosshairStatus }}</p>
                <p v-if="dryRun.event_hold_age_ms != null" class="status">已按上次按下事件保持 · 距物理按键报文 {{ (dryRun.event_hold_age_ms / 1000).toFixed(1) }} 秒</p>
              </div>

              <div v-if="realStandbyProfiles.length" class="subpanel">
                <div class="subpanel-head">
                  <p class="subpanel-title">{{ dryRun.mode === 'real' ? '待命方案（按哪个热键激活哪个）' : '已启用的按住触发方案' }}</p>
                  <button type="button" class="button compact" @click="page = '方案配置'">修改方案</button>
                </div>
                <ul class="standby-list" aria-label="真实跟随待命方案">
                  <li v-for="entry in dryRun.mode === 'real' ? armedProfiles : realStandbyProfiles" :key="entry.id"
                    class="standby-row" :class="{ down: dryRun.profile_id === entry.id }"
                    :aria-current="dryRun.profile_id === entry.id ? 'true' : undefined">
                    <span class="standby-name">{{ entry.name }}</span>
                    <div class="standby-tags">
                      <span>{{ profileKeys(entry.mask) || '未设键' }}</span>
                      <span>{{ entry.maskAxes ? '屏蔽手移' : '叠加手移' }}</span>
                      <span>{{ crosshair.enabled && entry.useCrosshairCheck ? '无准星暂停' : '不检准星' }}</span>
                      <span v-if="entry.instantLock">极速甩枪</span>
                    </div>
                  </li>
                </ul>
              </div>

              <p v-if="dryError || profileError" class="status fault" role="alert">{{ dryError || profileError }}</p>
              <p v-if="dryRun.last_stop" class="hint">上次停止 · {{ new Date(dryRun.last_stop.at_ms).toLocaleTimeString('zh-CN', { hour12: false }) }} · {{ dryRun.last_stop.reason }}</p>

              <details class="inspector">
                <summary>展开目标锁定坐标与调度明细</summary>
                <div class="stack">
                  <div v-if="rangeDiagram" class="range-diagram" role="img" aria-label="NDI 有效范围示意"
                    :style="{ aspectRatio: rangeDiagram.aspectRatio }">
                    <span class="range-circle" :style="rangeDiagram.ring"></span>
                    <span v-if="rangeDiagram.anchor" class="range-anchor" :style="rangeDiagram.anchor"></span>
                  </div>
                  <dl class="state-list">
                    <div><dt>选择原因</dt><dd>{{ candidate?.selection_reason ?? '—' }}</dd></div>
                    <div><dt>锁定 / Track 编号</dt><dd>{{ candidate ? `${candidate.lock_id} / ${candidate.track_id}` : '—' }}</dd></div>
                    <div><dt>目标速度 X / Y</dt><dd>{{ candidate ? candidate.target_velocity_px_s.map(v => format(v)).join(' / ') + ' px/s' : '—' }}</dd></div>
                    <div><dt>当前有效半径</dt><dd>{{ candidate ? format(candidate.range_px) + ' px' : '—' }}</dd></div>
                    <div><dt>已调度 / 已过期</dt><dd>{{ dryRun.scheduled ?? 0 }} / {{ dryRun.expired ?? 0 }}</dd></div>
                    <div><dt>最近队列等待</dt><dd>{{ format(dryRun.queue_ms, 2) }} ms</dd></div>
                    <div><dt>检测框中心</dt><dd>{{ candidate?.center.map(v => format(v)).join(', ') ?? '—' }}</dd></div>
                    <div><dt>目标瞄点坐标</dt><dd>{{ candidate?.anchor.map(v => format(v)).join(', ') ?? '—' }}</dd></div>
                    <div><dt>当前准星坐标</dt><dd>{{ candidate?.reference.map(v => format(v)).join(', ') ?? '—' }}</dd></div>
                    <div><dt>归一化坐标</dt><dd>{{ candidate?.normalized.map(v => format(v, 3)).join(', ') ?? '—' }}</dd></div>
                    <div><dt>瞄点距准星偏差</dt><dd>{{ candidate?.offset.map(v => format(v)).join(', ') ?? '—' }}</dd></div>
                    <div><dt>实际换算系数 X / Y</dt><dd>{{ candidate?.signed_scale.map(v => format(v, 6)).join(' / ') ?? '—' }}</dd></div>
                    <div><dt>选择 / 收帧延迟</dt><dd>{{ candidate ? `${format(candidate.decision_ms, 3)} / ${candidate.latency_ms} ms` : '—' }}</dd></div>
                  </dl>
                </div>
              </details>
            </section>
          </div>
        </div>

        <section class="card">
          <div class="card-head">
            <h2>推理与系统性能</h2>
            <button type="button" class="button compact" @click="page = '设备与推理'">推理 · {{ engineHealth.text }}</button>
          </div>
          <div class="kpi-strip">
            <div class="kpi-box">
              <span class="kpi-label">推理吞吐</span>
              <div class="kpi-value">{{ format(inference?.inference_fps ?? inference?.fps) }} <span>FPS</span></div>
            </div>
            <div class="kpi-box">
              <span class="kpi-label">收帧至坐标均值</span>
              <div class="kpi-value">{{ format(inference?.receiver_avg, 2) }} <span>ms</span></div>
            </div>
            <div class="kpi-box">
              <span class="kpi-label">收帧至坐标 P95</span>
              <div class="kpi-value">{{ format(inference?.receiver_p95, 2) }} <span>ms</span></div>
            </div>
            <div class="kpi-box">
              <span class="kpi-label">整卡显存占用</span>
              <div class="kpi-value">{{ gpu?.used_mib ?? '—' }} <span>MiB</span></div>
            </div>
          </div>
          <details class="inspector">
            <summary>展开全链路队列与模型耗时明细</summary>
            <dl class="metrics-grid">
              <div><dt>模型平均延迟</dt><dd>{{ format(modelAverage, 2) }} <span>ms</span></dd></div>
              <div><dt>收帧至坐标 P99</dt><dd>{{ format(inference?.receiver_p99, 2) }} <span>ms</span></dd></div>
              <div><dt>目标选择计算</dt><dd>{{ format(candidate?.decision_ms, 3) }} <span>ms</span></dd></div>
              <div><dt>NDI 等帧均值</dt><dd>{{ format(stream?.ndi_capture_wait_avg, 2) }} <span>ms</span></dd></div>
              <div><dt>NDI 帧复制均值</dt><dd>{{ format(stream?.ndi_copy_avg, 2) }} <span>ms</span></dd></div>
              <div><dt>原帧队列等待</dt><dd>{{ format(inference?.raw_wait_avg, 2) }} <span>ms</span></dd></div>
              <div><dt>预处理耗时</dt><dd>{{ format(inference?.preprocess_avg, 2) }} <span>ms</span></dd></div>
              <div><dt>推理队列等待</dt><dd>{{ format(inference?.prepared_wait_avg, 2) }} <span>ms</span></dd></div>
            </dl>
          </details>
        </section>
      </div>

      <!-- ==================== 设备与推理 ==================== -->
      <div v-else-if="page === '设备与推理'" class="two-col-stretch">
        <section class="card">
          <div class="card-head">
            <h2>NDI 视频输入</h2>
            <span class="pill" :class="ndiHealth.tone">{{ ndiHealth.text }}</span>
          </div>
          <label for="source">设备 A 视频源</label>
          <div class="input-group">
            <select id="source" v-model="sourceSelection" :disabled="!sourceOptions.length">
              <option v-if="!sourceOptions.length" value="">无可用视频源</option>
              <option v-for="source in sourceOptions" :key="source.key" :value="source.key">{{ source.name }}</option>
            </select>
            <button class="button" type="button" :disabled="!ready || discovering || startingWork" @click="discover">
              {{ discovering ? '发现中…' : '发现' }}
            </button>
          </div>
          <div class="button-group">
            <button class="button primary" type="button" :disabled="!ready || !selectedSource || startingWork" @click="changeStream(selectedSource)">接收视频</button>
            <button class="button" type="button" :disabled="!ready || startingWork || streamState === 'idle'" @click="changeStream(null)">断开</button>
          </div>
          <p class="status" :class="{ fault: streamState === 'error' || streamState === 'lost' }" aria-live="polite">{{ streamLabel }}</p>
        </section>

        <section class="card">
          <div class="card-head">
            <h2>推理引擎与 ONNX 模型</h2>
            <span class="pill" :class="engineHealth.tone">{{ engineHealth.text }}</span>
          </div>
          <label for="model-engine">推理后端引擎</label>
          <select id="model-engine" v-model="requestedEngine" :disabled="modelControlsBusy" @change="loadModel">
            <option v-for="engine in engineOptions" :key="engine" :disabled="!providers.includes(engine)" :value="engine">
              {{ engine }}
            </option>
          </select>
          <label for="model-file">ONNX 模型文件</label>
          <div class="input-group">
            <select id="model-file" v-model="selectedModel" :disabled="modelControlsBusy || !modelFiles.length" @change="loadModel">
              <option v-if="!modelFiles.length" :value="selectedModel">{{ selectedModel }}</option>
              <option v-for="file in modelFiles" :key="file" :value="file">{{ file }}</option>
            </select>
            <button class="button" type="button" :disabled="modelControlsBusy" @click="refreshModels">刷新</button>
          </div>
          <div class="button-group">
            <button class="button primary" type="button" :disabled="modelControlsBusy || !providers.includes(requestedEngine)" @click="loadModel">
              {{ loadingModel ? '加载中…' : '开启推理' }}
            </button>
            <button class="button danger" type="button" :disabled="modelControlsBusy || (!activeEngine && !modelError)" @click="unloadModel">
              {{ unloadingModel ? '关闭中…' : '关闭推理' }}
            </button>
            <button class="button" type="button" :disabled="!ready || cudaChecking" @click="checkCuda">CUDA 自检</button>
          </div>
          <p class="status" :class="{ fault: modelError && !unloadingModel }" aria-live="polite">{{ modelStatus }}</p>
          <p v-if="cudaStatus" class="status" aria-live="polite">{{ cudaStatus }}</p>
        </section>

        <section class="card">
          <div class="card-head">
            <h2>KMBox NET 连接与物理监控</h2>
            <span class="pill" :class="kmboxHealth.tone">{{ kmboxHealth.text }}</span>
          </div>
          <div class="form-grid">
            <label>盒子 IPv4<input v-model.trim="boxAddress" placeholder="例如 192.168.2.188" /></label>
            <label>盒子命令端口<input v-model.number="boxPort" type="number" min="1" max="65535" placeholder="盒屏幕显示端口" /></label>
            <label>盒子 UUID（8 位）<input v-model.trim="boxUuid" maxlength="11" autocomplete="off" placeholder="盒屏幕显示字母数字" /></label>
            <label>设备 B 本地收包端口<input v-model.number="monitorPort" type="number" min="1024" max="49151" /></label>
          </div>
          <p class="hint">前 3 项照 KMBox 屏幕填写；「设备 B 本地收包端口」填本机未占用 UDP 端口即可（默认 12345）。</p>
          <div class="button-group">
            <button class="button primary" type="button" :disabled="!ready || startingWork || !boxAddress || !boxPort || !boxUuid"
              @click="monitor({ cmd: 'connect', ip: boxAddress, port: Number(boxPort), uuid: boxUuid })">连接盒子</button>
            <button class="button" type="button" :disabled="startingWork || !kmBox?.connected || kmBox?.monitoring"
              @click="monitor({ cmd: 'monitor', port: Number(monitorPort) })">开启监控</button>
            <button class="button" type="button" :disabled="startingWork || !kmBox?.monitoring" @click="monitor({ cmd: 'stop_monitor' })">关闭监控</button>
            <button class="button" type="button" :disabled="startingWork || !kmBox?.connected" @click="monitor({ cmd: 'disconnect' })">断开</button>
            <button class="button" type="button" :disabled="!kmBox?.monitoring || kmBox.halted || kmBox.wire_trace_active"
              @click="monitor({ cmd: 'trace_wire' })">{{ kmBox?.wire_trace_active ? '录制抓包中…' : '录制 30s 抓包（排障）' }}</button>
          </div>
          <p class="status">{{ kmBox?.connection ?? '未连接' }} · {{ kmBox?.monitor ?? '监控已关闭' }} · 有效报文 {{ kmBox?.reports ?? 0 }}</p>
          <p v-if="xyStatus" class="status" :class="{ fault: xyRecoveryPending }" role="status">{{ xyStatus }}</p>
          <p v-if="boxError" class="status fault" role="alert">{{ boxError }}</p>

          <div class="subpanel">
            <div class="subpanel-head"><p class="subpanel-title">物理五键实时状态</p></div>
            <div class="keys-row-5" aria-label="物理按键状态">
              <div v-for="(key, index) in pointerKeys" :key="key" class="key-chip"
                :class="{ down: kmBox && kmBox.buttons >= 0 && (kmBox.buttons & (1 << index)) }">
                {{ key }} · {{ !kmBox || kmBox.buttons < 0 ? '未知' : (kmBox.buttons & (1 << index)) ? '按下' : '松开' }}
              </div>
            </div>
          </div>

          <details class="inspector">
            <summary>展开报文心跳与静止持键统计</summary>
            <dl class="state-list">
              <div><dt>最近物理报文</dt><dd>{{ kmBox && kmBox.age_ms >= 0 ? `${kmBox.age_ms} ms 前` : '—' }}</dd></div>
              <div><dt>心跳应答数</dt><dd>{{ kmBox?.heartbeat_acks ?? 0 }}</dd></div>
              <div><dt>最大间隔 / 忽略包</dt><dd>{{ kmBox?.longest_gap_ms ?? '—' }} ms / {{ kmBox?.ignored_reports ?? '—' }} 包</dd></div>
              <div><dt>静止持键段</dt><dd>{{ kmBox?.stationary_reports ?? '—' }} 包 · {{ kmBox?.stationary_ms ?? '—' }} ms</dd></div>
              <div><dt>静止持键最大间隔</dt><dd>{{ kmBox?.stationary_max_gap_ms ?? '—' }} ms</dd></div>
            </dl>
          </details>

          <p v-if="holdDiagnostics" class="hint">五键以有效物理报文为准。超过 1200 ms 后状态未知，Dry Run 锁止。</p>
        </section>

        <section class="card">
          <div class="card-head">
            <h2>推理性能与缓存诊断（只读）</h2>
            <span class="pill" :class="activeEngine ? 'ok' : 'idle'">{{ activeEngine ? '运行中' : '待启动' }}</span>
          </div>
          <p class="hint">此卡片仅展示显卡推理实况，无需手动配置。</p>
          <dl class="state-list">
            <div><dt>实际执行后端</dt><dd>{{ activeEngine || '—' }} {{ backend?.version }}</dd></div>
            <div><dt>计算精度</dt><dd>{{ backend?.precision ?? '—' }}</dd></div>
            <div><dt>TensorRT 引擎缓存</dt><dd>{{ backend?.cache === 'hit' ? '已命中（秒开）' : backend?.cache === 'built' ? '已新建' : backend?.cache ?? '—' }}</dd></div>
            <div><dt>RTX 运行时缓存</dt><dd>{{ backend?.jit_cache ?? '—' }}</dd></div>
            <div><dt>模型单帧 P95 / P99 耗时</dt><dd>{{ format(inference?.model_p95, 2) }} / {{ format(inference?.model_p99, 2) }} ms</dd></div>
            <div><dt>等待图像预处理</dt><dd>{{ format(inference?.before_preprocess_avg, 2) }} ms</dd></div>
            <div><dt>图像格式转换/缩放</dt><dd>{{ format(inference?.preprocess_avg, 2) }} ms</dd></div>
            <div><dt>等待送入显卡推理</dt><dd>{{ format(inference?.prepared_wait_avg, 2) }} ms</dd></div>
          </dl>
        </section>
      </div>

      <!-- ==================== 方案配置 ==================== -->
      <div v-else-if="page === '方案配置'" class="overview-stack">
        <section class="card profile-strip">
          <div class="card-head">
            <div>
              <h2>热键方案切换与管理</h2>
              <p class="hint">可为不同枪械/开镜习惯建立多套方案，同时启用的按住方案会自动待命。</p>
            </div>
            <div class="button-group">
              <button class="button compact primary" type="button" @click="addProfile">+ 新建方案</button>
              <button class="button compact" type="button" :disabled="configBusy" @click="exportConfiguration">导出</button>
              <button class="button compact" type="button" :disabled="configBusy || realArming" @click="backupInput?.click()">导入</button>
              <button class="button compact" type="button" :disabled="configBusy || realArming || !previousBackup"
                @click="changeConfiguration(async () => JSON.stringify(previousBackup), '已恢复上次导入前的配置')">恢复上次</button>
              <input ref="backupInput" type="file" accept=".json,application/json" hidden @change="importConfiguration" />
            </div>
          </div>

          <div class="profile-tabs" role="tablist" aria-label="热键方案列表">
            <button v-for="entry in profiles" :key="entry.id" type="button" role="tab"
              :aria-selected="selection === entry.id"
              class="profile-tab"
              :class="{ selected: selection === entry.id, conflict: conflicts.some(item => item.id === entry.id) }"
              @click="selection = entry.id">
              <span class="dot" :class="entry.enabled ? 'ok' : 'idle'"></span>
              <span class="profile-tab-name">{{ entry.name }}</span>
              <span class="profile-tab-keys">{{ profileKeys(entry.mask) || '无热键' }}</span>
              <span class="profile-tab-tag">{{ entry.mode === 'hold' ? '按住' : '切换' }}</span>
            </button>
          </div>

          <p v-if="conflicts.length" class="status fault" role="alert">按键重复：{{ conflicts.map(entry => entry.name).join('、') }}</p>
          <p v-else-if="profileError" class="status fault" role="alert">{{ profileError }}</p>
          <p v-if="configStatus" class="status" :class="{ fault: configFailed }" aria-live="polite">{{ configStatus }}</p>

          <details class="inspector">
            <summary>全局识别类别总开关（默认全选 0–6，一般无需改动 · 当前画面框 {{ inference?.count ?? '—' }} 个）</summary>
            <div class="stack">
              <p class="hint">这里控制所有方案共同允许识别的模型类别总集；若只想让当前方案锁特定类别（例如只锁头或某阵营），请在下方「锁定目标与瞄准位置」选择。</p>
              <div class="key-list">
                <label v-for="id in classIds" :key="id" class="key-chip" :class="{ down: enabledClasses.includes(id) }">
                  <input v-model="enabledClasses" type="checkbox" :value="id" />类别 {{ id }}
                </label>
              </div>
            </div>
          </details>
        </section>

        <div class="two-col">
          <div class="column-stack">
            <section class="card">
              <div class="card-head">
                <h2>1. 触发按键与防误触 · {{ profile.name }}</h2>
                <button class="button compact danger" type="button" :disabled="profiles.length < 2" @click="deleteProfile">删除方案</button>
              </div>
              <div class="form-grid">
                <label>方案名称<input v-model.trim="profile.name" maxlength="36" /></label>
                <label>触发方式
                  <select v-model="profile.mode">
                    <option value="hold">按住触发（真实跟随必选）</option>
                    <option value="toggle" :disabled="(profile.mask & 3) === 3">按一下切换（仅模拟测试）</option>
                  </select>
                </label>
              </div>

              <div class="subpanel">
                <div class="subpanel-head">
                  <p class="subpanel-title">鼠标触发按键（可组合多键）</p>
                  <label class="inline-check"><input v-model="profile.enabled" type="checkbox" />启用此方案</label>
                </div>
                <div class="key-list">
                  <label v-for="(key, index) in pointerKeys" :key="key" class="key-chip" :class="{ down: !!(profile.mask & (1 << index)) }">
                    <input type="checkbox" :checked="!!(profile.mask & (1 << index))"
                      @change="pressKey(index, ($event.target as HTMLInputElement).checked)" />{{ key }}
                  </label>
                </div>
                <p class="hint">{{ (profile.mask & 3) === 3 ? '已选左右键组合：须同时按住才生效，松开任一键立刻停止；且强制为按住模式。' : '多套按住方案可同时待命；同时按下时按键更多者优先。' }}</p>
              </div>

              <div class="check-stack">
                <label v-if="!holdDiagnostics && profile.mode === 'hold'" class="check-card">
                  <input v-model="profile.maskAxes" type="checkbox" />
                  <span class="check-card-body">
                    <span class="check-card-title">锁定期间屏蔽手移鼠标（防叠加乱飘）</span>
                    <span class="check-card-hint">{{ profile.maskAxes ? '开启：按住热键期间设备 A 只响应 AI 移动，松手瞬间恢复手移。' : '关闭：按住期间手动移动与 AI 移动将同时叠加（压枪时可用）。' }}</span>
                  </span>
                </label>
                <label class="check-card">
                  <input v-model="profile.useCrosshairCheck" type="checkbox" />
                  <span class="check-card-body">
                    <span class="check-card-title">无准星时自动暂停（切枪/开背包防误锁）</span>
                    <span class="check-card-hint">画面准星消失时自动停发移动指令，需在「准星与校准」页开启检测并取色。</span>
                  </span>
                </label>
                <label v-if="!holdDiagnostics && profile.mode === 'hold'" class="check-card">
                  <input v-model="profile.eventPreview" type="checkbox" />
                  <span class="check-card-body">
                    <span class="check-card-title">模拟测试免按键超时锁止</span>
                    <span class="check-card-hint">仅用于「模拟测试（只算不移）」：就绪后直接待命，松键后自动恢复等下一次按下。</span>
                  </span>
                </label>
              </div>
            </section>

            <section class="card">
              <div class="card-head">
                <h2>2. 锁定目标与瞄准部位</h2>
              </div>
              <div class="form-grid">
                <label>目标类别筛选
                  <select v-model="profile.scope">
                    <option value="all">全部已启用类别</option>
                    <option value="single">只锁单个类别</option>
                    <option value="custom">自定义多类别</option>
                  </select>
                </label>
                <label>多目标优先选谁
                  <select v-model="profile.priority">
                    <option value="closest">离准星最近（推荐）</option>
                    <option value="confidence">AI 把握度最高</option>
                    <option value="largest">目标框最大（通常最近）</option>
                  </select>
                </label>
              </div>

              <label v-if="profile.scope === 'single'">指定锁定的类别
                <select v-model="profile.single"><option v-for="id in classIds" :key="id" :value="id">类别 {{ id }}</option></select>
              </label>
              <div v-if="profile.scope === 'custom'" class="key-list">
                <label v-for="id in classIds" :key="id" class="key-chip" :class="{ down: profile.classes.includes(id) }">
                  <input v-model="profile.classes" type="checkbox" :value="id" />类别 {{ id }}
                </label>
              </div>

              <div class="subpanel">
                <div class="subpanel-head"><p class="subpanel-title">核心锁定条件与瞄点位置</p></div>
                <div class="form-grid">
                  <label>AI 识别把握度门槛 (%)<input v-model.number="profile.confidence" type="number" min="55" max="100" /></label>
                  <label>最大索敌范围 (%)<input v-model.number="profile.rangePercent" type="number" min="1" max="100"
                    @change="profile.dynamicRange !== undefined && (profile.dynamicRange = Math.min(profile.dynamicRange, profile.rangePercent))" /></label>
                  <label>瞄点左右偏移 (%)<input v-model.number="profile.anchorX" type="number" min="-50" max="50" /></label>
                  <label>瞄点上下偏移 (%)<input v-model.number="profile.anchorY" type="number" min="-50" max="50" /></label>
                </div>
                <div class="anchor-quick-row">
                  <span class="hint">快速定瞄点高度（当前：{{ anchorZoneHint }}）：</span>
                  <div class="button-group">
                    <button type="button" class="button compact" @click="profile.anchorY = -35">偏头 (-35%)</button>
                    <button type="button" class="button compact" @click="profile.anchorY = -20">上胸 (-20%)</button>
                    <button type="button" class="button compact" @click="profile.anchorY = 0">正中心 (0%)</button>
                  </div>
                </div>
                <p class="hint">把握度越高越少误锁杂物；索敌范围 100% = 准星到画面上下边的距离；上下偏移负值往上（瞄头）、正值往下。</p>
              </div>

              <details class="inspector">
                <summary>进阶目标设定（防跳目标、遮挡保持、动态扩圈与准星中心）</summary>
                <div class="stack">
                  <div class="form-grid">
                    <label>换人防跳帧数 (1–8 帧)<input v-model.number="profile.switchConfirmFrames" type="number" min="1" max="8" /></label>
                    <label>短暂遮挡保持 (ms)<input v-model.number="profile.lostWaitMs" type="number" min="0" max="500" /></label>
                    <label>准星基准 X (%)<input v-model.number="profile.referenceX" type="number" min="0" max="100" /></label>
                    <label>准星基准 Y (%)<input v-model.number="profile.referenceY" type="number" min="0" max="100" /></label>
                  </div>
                  <p class="hint">防跳帧数防止路人闪过瞬间换锁（建议 2 帧）；遮挡保持是目标闪烁丢失时原地等多少毫秒不换人；准星居中时 X/Y 填 50%。</p>
                  <div class="dynamic-range-row">
                    <label class="inline-check">
                      <input type="checkbox" :checked="profile.dynamicRange !== undefined"
                        @change="profile.dynamicRange = ($event.target as HTMLInputElement).checked ? Math.min(50, profile.rangePercent) : undefined" />动态扩大索敌圈（平时仅锁小圈，锁住高速移动目标后放大至最大范围）
                    </label>
                    <label v-if="profile.dynamicRange !== undefined">初始小圈半径 (%)
                      <input v-model.number="profile.dynamicRange" type="number" min="1" :max="profile.rangePercent" />
                    </label>
                  </div>
                </div>
              </details>

              <details class="inspector">
                <summary>按类别单独覆盖（给特定类别设不同阈值、优先级或瞄点）</summary>
                <div class="stack">
                  <p class="hint">阈值留空表示继承上方统一门槛；同时出现多类目标时「优先级」数字越大越先锁。</p>
                  <div v-for="id in classIds" :key="id" class="class-override-row">
                    <div class="form-grid-3">
                      <label>类别 {{ id }} 门槛 (%)
                        <input v-if="profile.classRules[id]" v-model.number="profile.classRules[id].threshold" type="number" min="55" max="100" placeholder="继承" />
                      </label>
                      <label>类别 {{ id }} 优先级
                        <input v-if="profile.classRules[id]" v-model.number="profile.classRules[id].priority" type="number" min="-100" max="100" />
                      </label>
                      <label v-if="profile.classRules[id]" class="inline-check align-end-check">
                        <input type="checkbox" :checked="!!profile.classRules[id].anchor"
                          @change="profile.classRules[id].anchor = ($event.target as HTMLInputElement).checked ? [profile.anchorX, profile.anchorY] : undefined" />单独定瞄点
                      </label>
                    </div>
                    <div v-if="profile.classRules[id]?.anchor" class="form-grid">
                      <label>左右偏移 (%)<input v-model.number="profile.classRules[id].anchor![0]" type="number" min="-50" max="50" /></label>
                      <label>上下偏移 (%)<input v-model.number="profile.classRules[id].anchor![1]" type="number" min="-50" max="50" /></label>
                    </div>
                  </div>
                </div>
              </details>
            </section>
          </div>

          <div class="column-stack">
            <section class="card">
              <div class="card-head">
                <h2>3. 灵敏度与硬件校准</h2>
                <div class="page-head-meta">
                  <span class="pill" :class="hasCurrentCalibration(profile) ? 'ok' : 'warn'">
                    {{ hasCurrentCalibration(profile) ? '校准已匹配' : '待完成校准' }}
                  </span>
                  <button class="button compact" type="button" @click="page = '准星与校准'">前往校准</button>
                  <button v-if="reusableCalibration" class="button compact primary" type="button" @click="reuseCalibration">沿用已有校准</button>
                </div>
              </div>

              <div class="subpanel">
                <div class="subpanel-head"><p class="subpanel-title">游戏内跟随倍率（日常手感只调这里）</p></div>
                <div class="form-grid">
                  <label>水平跟随倍率 (X)<input v-model.number="profile.trackingGain[0]" type="number" min="0.01" max="2" step="0.01" /></label>
                  <label>垂直跟随倍率 (Y)<input v-model.number="profile.trackingGain[1]" type="number" min="0.01" max="2" step="0.01" /></label>
                </div>
                <p class="hint">觉得游戏里拉不到头或跟得慢就调大，觉得容易甩过头或画圈就调小（默认 0.35；不同开镜方案可设不同倍率）。</p>
              </div>

              <details class="inspector">
                <summary>底层硬件校准比例（{{ format(profile.gainX, 3) }} / {{ format(profile.gainY, 3) }} · 自动算出，勿随意改）</summary>
                <div class="stack">
                  <p class="hint">此数值由「准星与校准」实测 +10 桌面像素后自动换算并锁定校验。手动修改会破坏「校准已匹配」状态，导致无法启动真实跟随。</p>
                  <div class="form-grid">
                    <label>底层水平比例<input v-model.number="profile.gainX" type="number" min="0.01" max="10" step="0.01" /></label>
                    <label>底层垂直比例<input v-model.number="profile.gainY" type="number" min="0.01" max="10" step="0.01" /></label>
                  </div>
                  <div class="key-list">
                    <label class="key-chip" :class="{ down: profile.invertX }"><input v-model="profile.invertX" type="checkbox" />反转水平方向</label>
                    <label class="key-chip" :class="{ down: profile.invertY }"><input v-model="profile.invertY" type="checkbox" />反转垂直方向</label>
                  </div>
                </div>
              </details>
            </section>

            <section class="card">
              <div class="card-head">
                <h2>4. 瞄准手感与移动曲线</h2>
                <div class="button-group" aria-label="一键手感预设">
                  <button type="button" class="button compact" @click="applyMotionPreset('steady')">稳健跟枪</button>
                  <button type="button" class="button compact" @click="applyMotionPreset('agile')">敏捷点射</button>
                  <button type="button" class="button compact" @click="applyMotionPreset('snap')">极速瞬锁</button>
                </div>
              </div>
              <p class="hint">点上方按钮可一键套用常用 FPS 手感预设（仅改本卡片曲线参数，不影响热键与校准）。</p>

              <div class="subpanel">
                <div class="subpanel-head">
                  <p class="subpanel-title">基础手感与防抖（常用项）</p>
                  <label class="inline-check">
                    <input type="checkbox" :checked="!!profile.deadZoneAxes"
                      @change="profile.deadZoneAxes = ($event.target as HTMLInputElement).checked ? [profile.deadZonePx, profile.deadZonePx] : undefined" />分轴死区
                  </label>
                </div>
                <div class="form-grid">
                  <label>控制模式
                    <select v-model="profile.motion.algorithm">
                      <option value="pd">智能防过冲 (PD · 推荐)</option>
                      <option value="p">纯线性跟随 (P)</option>
                    </select>
                  </label>
                  <label>跟随顺滑度 / 缓冲 (ms)<input v-model.number="profile.smoothHalfLifeMs" type="number" min="0" max="150" step="0.1" /></label>
                  <label v-if="!profile.deadZoneAxes">防抖静止死区 (px)<input v-model.number="profile.deadZonePx" type="number" min="0" max="96" step="0.1" /></label>
                  <template v-else>
                    <label>水平静止死区 (px)<input v-model.number="profile.deadZoneAxes[0]" type="number" min="0" max="96" step="0.1" /></label>
                    <label>垂直静止死区 (px)<input v-model.number="profile.deadZoneAxes[1]" type="number" min="0" max="96" step="0.1" /></label>
                  </template>
                  <label>最高移鼠速度 (单位/秒)<input v-model.number="profile.maxSpeed" type="number" min="90" max="1200" /></label>
                </div>
                <p class="hint">缓冲 0 = 零延迟紧跟，10–25 ms = 丝滑稳枪；防抖死区指准星进入瞄点多少像素内就停手，防止在目标身上细微抽搐。</p>
              </div>

              <div class="subpanel">
                <div class="subpanel-head">
                  <p class="subpanel-title">极速甩枪模式（一帧直达）</p>
                  <label class="inline-check">
                    <input v-model="profile.instantLock" type="checkbox" @change="toggleInstantLock(profile)" />开启极速甩枪
                  </label>
                </div>
                <p class="hint">
                  {{ profile.instantLock
                    ? '已开启：目标在切换距离外时，跳过加速斜坡单包大跨度直接甩过去；甩完等冷却结束再精细跟枪。'
                    : '未开启（默认）：采用平滑加速两段式拉枪，轨迹更自然，适合步枪连发跟枪。' }}
                </p>
                <div v-if="profile.instantLock" class="form-grid">
                  <label>甩枪后冷却等待 (ms)<input v-model.number="profile.snapCooldownMs" type="number" min="0" max="150" /></label>
                  <label>单次最大步长 (单位)<input v-model.number="profile.maxStep" type="number" min="1" max="2048" /></label>
                </div>
              </div>

              <details class="inspector">
                <summary>进阶曲线微调（远距拉枪倍率、防过冲刹车、提前量与加速度）</summary>
                <div class="stack">
                  <label class="inline-check"><input v-model="profile.motion.adaptive" type="checkbox" />高速目标自动加速跟紧（目标横移快时自动减小缓冲）</label>
                  <div class="form-grid">
                    <label>远距拉枪倍率 (1–8)<input v-model.number="profile.motion.acquisitionGain" type="number" min="1" max="8" step="0.1" /></label>
                    <label>切换精细跟枪距离 (px)<input v-model.number="profile.motion.transitionPx" type="number" min="1" max="160" step="0.1" /></label>
                    <template v-if="profile.motion.algorithm === 'pd'">
                      <label>X 刹车防过冲权重 (ms)<input v-model.number="profile.motion.derivativeMs[0]" type="number" min="0" max="120" /></label>
                      <label>Y 刹车防过冲权重 (ms)<input v-model.number="profile.motion.derivativeMs[1]" type="number" min="0" max="120" /></label>
                    </template>
                    <label>移动提前量预测 (ms)<input v-model.number="profile.motion.predictionMs" type="number" min="0" max="80" /></label>
                    <label>贴近目标减速区 (px)<input v-model.number="profile.motion.slowRadiusPx" type="number" min="0" max="160" /></label>
                    <label v-if="!profile.instantLock">单次最大步长 (1–2048)<input v-model.number="profile.maxStep" type="number" min="1" max="2048" /></label>
                    <label>起步加速度 (单位/秒²)<input v-model.number="profile.acceleration" type="number" min="1" max="20000" /></label>
                  </div>
                  <p class="hint">「切换精细跟枪距离」内进入近身跟枪；「刹车权重」防止追赶高速目标时甩过头；「移动提前量」抵消 NDI 画面延迟（建议 0–15 ms）。</p>
                </div>
              </details>
            </section>
          </div>
        </div>
      </div>

      <!-- ==================== 准星与校准 ==================== -->
      <div v-else-if="page === '准星与校准'" class="two-col-wide-left">
        <section class="card">
          <div class="card-head">
            <div>
              <h2>准星颜色防误锁（全局开关）</h2>
              <p class="hint">通过识别画面中心准星颜色，在切枪/开菜单/切视角时自动暂停跟随（各方案需单独勾选启用）。</p>
            </div>
            <label class="key-chip" :class="{ down: crosshair.enabled }">
              <input v-model="crosshair.enabled" type="checkbox" />开启准星检测
            </label>
          </div>
          <p class="status">当前跟随基准：{{ crosshairProfile.name }} 方案的准星中心（{{ crosshairProfile.referenceX }}% / {{ crosshairProfile.referenceY }}%）。</p>

          <div class="subpanel">
            <div class="subpanel-head"><p class="subpanel-title">扫描范围与抗闪烁</p></div>
            <div class="form-grid-3">
              <label>工作方式
                <select v-model="crosshair.mode">
                  <option value="gate">仅判断准星是否存在（常规）</option>
                  <option value="dynamic">判断存在 + 动态跟随准星偏移</option>
                </select>
              </label>
              <label>中心扫描半径 (px)<input type="number" min="1" max="120" :value="crosshair.radiusPx"
                @change="crosshair.radiusPx = crosshairNumber($event, crosshair.radiusPx, 1, 120)" /></label>
              <label>至少命中像素数<input type="number" min="1" max="500" :value="crosshair.minPixels"
                @change="crosshair.minPixels = crosshairNumber($event, crosshair.minPixels, 1, 500)" /></label>
              <label v-if="crosshair.mode === 'dynamic'">动态准星最大偏移 (px)<input type="number" min="1" max="40" :value="crosshair.maxOffsetPx"
                @change="crosshair.maxOffsetPx = crosshairNumber($event, crosshair.maxOffsetPx, 1, 40)" /></label>
              <label>抗闪烁容错帧数<input type="number" min="0" max="6" :value="crosshair.graceFrames"
                @change="crosshair.graceFrames = crosshairNumber($event, crosshair.graceFrames, 0, 6)" /></label>
            </div>
            <p class="hint">抗闪烁容错：枪口火光遮挡准星几帧内先不急着暂停；动态模式下会自动把准星识别重心当作新瞄准中心。</p>
          </div>

          <div class="subpanel">
            <div class="subpanel-head">
              <p class="subpanel-title">准星颜色样本（最多 8 种）</p>
              <div class="button-group" aria-label="添加准星颜色预设">
                <button v-for="preset in crosshairPresets" :key="preset.name" type="button" class="button compact"
                  :disabled="crosshair.colors.length >= 8" @click="addCrosshairColor(preset)">+ {{ preset.name }}</button>
              </div>
            </div>
            <div class="color-rows">
              <div v-for="color in crosshair.colors" :key="color.id" class="color-row">
                <label class="key-chip" :class="{ down: color.enabled }"><input v-model="color.enabled" type="checkbox" />启用 {{ color.name }}</label>
                <label class="color-swatch-wrap">
                  <input type="color" :value="crosshairHex(color.rgb)" :aria-label="'编辑' + color.name + '颜色'"
                    @input="editCrosshairColor(color, $event)" />
                  <span>{{ color.rgb.join(' / ') }}</span>
                </label>
                <label class="color-tol">色差容差
                  <input type="number" min="0" max="150" :value="color.tolerance"
                    @change="color.tolerance = crosshairNumber($event, color.tolerance, 0, 150)" />
                </label>
                <button type="button" class="button compact" @click="startCrosshairSample(color)">从画面取色</button>
                <button type="button" class="button compact danger" :aria-label="'删除' + color.name + '颜色'"
                  @click="crosshair.colors = crosshair.colors.filter(item => item.id !== color.id)">删除</button>
              </div>
            </div>
            <p v-if="!crosshair.colors.some(color => color.enabled)" class="status">请至少勾选启用一种准星颜色。</p>
          </div>

          <p v-if="crosshairSampleMessage" class="status" role="status">{{ crosshairSampleMessage }}</p>
          <p v-if="crosshairSyncError" class="status fault" role="alert">准星检测设置同步失败，详情见运行日志。</p>
        </section>

        <div class="column-stack">
          <section class="card">
            <div class="card-head">
              <h2>KMBox 桌面单步校准</h2>
              <button class="button compact" type="button" :disabled="dryRun.mode === 'real' || realArming || startingWork" @click="openKmBoxAcceptance">打开单步校准工具</button>
            </div>
            <p class="status">操作步骤：① 点「打开单步校准工具」，在设备 A 普通桌面测一次 +10 水平和 +10 垂直移动；② 把 NDI 画面下看到的实际像素差和设备 A 桌面分辨率填入下方；③ 保存即可开启真实跟随。</p>
            <p v-if="boxError" class="status fault" role="alert">{{ boxError }}</p>
            <div class="form-grid">
              <label>水平实测位移 (px)<input v-model.number="observedX" type="number" step="any" placeholder="例 13 或 -13" /></label>
              <label>垂直实测位移 (px)<input v-model.number="observedY" type="number" step="any" placeholder="例 13 或 -13" /></label>
              <label>设备 A 桌面宽 (px)<input v-model.number="desktopWidth" type="number" min="1" placeholder="例 2560" /></label>
              <label>设备 A 桌面高 (px)<input v-model.number="desktopHeight" type="number" min="1" placeholder="例 1440" /></label>
            </div>
            <div class="button-group">
              <button class="button primary" type="button" :disabled="observedX === '' || observedY === ''" @click="applyCalibration">
                保存到「{{ profile.name }}」
              </button>
              <button v-if="reusableCalibration && dryRun.mode !== 'real'" class="button" type="button" @click="reuseCalibration">
                沿用已有校准
              </button>
              <button v-if="standbyCalibrationSource && !realArming && dryRun.mode !== 'real'" class="button" type="button"
                @click="reuseStandbyCalibration">一键同步到全部待命方案</button>
            </div>
            <p v-if="calibrationStatus" class="status" :class="{ fault: calibrationFailed }" aria-live="polite">{{ calibrationStatus }}</p>

            <div v-if="realStandbyProfiles.length" class="subpanel">
              <div class="subpanel-head"><p class="subpanel-title">各待命方案校准检查</p></div>
              <ul class="standby-list">
                <li v-for="entry in realStandbyProfiles" :key="entry.id" class="standby-row">
                  <span class="standby-name">{{ entry.name }}</span>
                  <span class="pill" :class="hasCurrentCalibration(entry) ? 'ok' : 'warn'">
                    {{ hasCurrentCalibration(entry) ? '已匹配当前环境' : '待校准' }}
                  </span>
                </li>
              </ul>
            </div>
          </section>

          <section class="card">
            <div class="card-head">
              <h2>索敌圈范围预览 · {{ profile.name }}</h2>
              <span class="hint">准星基准 {{ profile.referenceX }}% / {{ profile.referenceY }}%</span>
            </div>
            <div class="diagram-row">
              <div class="range-diagram" role="img" aria-label="NDI 有效范围示意" :style="{ aspectRatio: rangeDiagram.aspectRatio }">
                <span class="range-circle" :style="rangeDiagram.ring"></span>
                <span v-if="rangeDiagram.anchor" class="range-anchor" :style="rangeDiagram.anchor"></span>
              </div>
              <div class="stack">
                <p class="status">最大索敌半径：{{ profile.rangePercent }}%</p>
                <p v-if="profile.dynamicRange !== undefined" class="status">初始小圈半径：{{ profile.dynamicRange }}%</p>
                <p v-if="rangeDiagram.offlineFallback" class="hint">未连接 NDI 视频，当前按 1:1 比例预览；接入视频后自动同步实测分辨率。</p>
                <p class="hint">要调整索敌范围或准星中心位置，请前往「方案配置」。</p>
              </div>
            </div>
          </section>
        </div>
      </div>

      <!-- ==================== 运行日志 ==================== -->
      <section v-else class="card">
        <div class="card-head">
          <h2>运行事件日志（最近 {{ visibleLogs.length }} / {{ logs.length }} 条）</h2>
          <div class="button-group">
            <button type="button" class="button compact" :class="{ primary: logFilter === 'all' }" @click="logFilter = 'all'">全部</button>
            <button type="button" class="button compact" :class="{ danger: logFilter === 'error' }" @click="logFilter = 'error'">
              仅异常 ({{ errorLogCount }})
            </button>
            <button class="button compact" type="button" :aria-pressed="deviceAOperation" @click="markDeviceAOperation">
              {{ deviceAOperation ? '结束设备 A 操作标记' : '开始设备 A 操作标记' }}
            </button>
            <button class="button compact" type="button" :disabled="!logs.length" @click="exportLog">导出日志</button>
            <button class="button compact danger" type="button" :disabled="!logs.length" @click="clearLogs">清空日志</button>
          </div>
        </div>
        <p v-if="logPath" class="status" aria-live="polite">日志已保存到 {{ logPath }}</p>
        <p v-if="logError" class="status fault" role="alert">{{ logError }}</p>
        <div class="log-console-box">
          <p v-if="!visibleLogs.length" class="log-empty">{{ logs.length ? '当前筛选条件下无日志记录' : '暂无运行日志' }}</p>
          <ul v-else class="log-lines" aria-label="最近 200 条运行事件">
            <li v-for="(entry, index) in visibleLogs" :key="index" :class="{ fault: entry.level === 'error' }">
              <time :datetime="entry.at.toISOString()">{{ entry.at.toLocaleTimeString('zh-CN', { hour12: false }) }}</time>
              <span>{{ entry.text }}</span>
            </li>
          </ul>
        </div>
      </section>
    </main>
  </div>
</template>
