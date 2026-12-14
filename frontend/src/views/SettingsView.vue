<template>
  <div class="space-y-6">
    <PageHeader title="系统设置" subtitle="推理配置、专注度评价参数与阈值标定，所有参数集中于此便于复现">
      <template #actions>
        <button class="btn btn-line" :disabled="busy" @click="reset">恢复默认</button>
        <button class="btn btn-solid" :disabled="busy" @click="save">
          <el-icon><Select /></el-icon>{{ busy ? '保存中…' : '保存配置' }}
        </button>
      </template>
    </PageHeader>

    <div v-if="!backendOnline" class="panel border-ochre-200 bg-ochre-50 px-4 py-3 flex items-center gap-3">
      <el-icon class="text-ochre-600"><Warning /></el-icon>
      <div class="text-[13px] text-ochre-700">
        未连接到后端服务，当前显示的是前端本地默认值，保存将失败。
        请先启动后端：<code class="font-mono">python server.py --port 8000</code>
      </div>
      <button class="btn btn-line btn-sm ml-auto shrink-0" @click="loadFromBackend">重新连接</button>
    </div>

    <div class="grid gap-6 lg:grid-cols-2 items-start">
      <!-- 推理配置 -->
      <section class="panel">
        <div class="panel-head">
          <h2 class="panel-title">推理配置</h2>
          <span class="panel-hint">对应 configs/default.yaml</span>
        </div>
        <div class="panel-body space-y-5">
          <div class="grid grid-cols-2 gap-4">
            <div>
              <label class="field-label">推理后端</label>
              <select v-model="cfg.backend" class="field">
                <option value="onnx">ONNX Runtime（当前已验证）</option>
              </select>
            </div>
            <div>
              <label class="field-label">数值精度</label>
              <select v-model="cfg.precision" class="field">
                <option value="fp32">FP32（当前已验证）</option>
              </select>
            </div>
            <div>
              <label class="field-label">关键点模型</label>
              <select v-model="cfg.kpModel" class="field">
                <option value="rtmw">YOLOX + RTMW-DW-L-M · 自定义136点</option>
              </select>
            </div>
            <div>
              <label class="field-label">输入短边（像素）</label>
              <input v-model.number="cfg.shortSide" type="number" class="field num" />
            </div>
          </div>

          <div class="pt-4 border-t border-line-soft">
            <div class="field-label">各模块执行间隔（帧）</div>
            <div class="grid grid-cols-2 gap-x-6 gap-y-2">
              <label v-for="it in intervals" :key="it.key" class="flex items-center justify-between gap-3 text-[13px]">
                <span class="text-ink-2">{{ it.label }}</span>
                <input v-model.number="cfg[it.key]" type="number" class="field-num" />
              </label>
            </div>
            <p class="text-[12px] text-ink-3 mt-3 leading-relaxed">
              姿态与专注度按间隔复用同一匿名轨迹的上次结果；身份识别与活体检测在匿名模式下不进入主链路。
            </p>
          </div>
        </div>
      </section>

      <!-- 阈值标定 -->
      <section class="panel">
        <div class="panel-head">
          <h2 class="panel-title">阈值标定</h2>
          <span class="panel-hint">对应 configs/calib.yaml</span>
        </div>
        <div class="panel-body space-y-5">
          <div class="grid grid-cols-2 gap-4">
            <div v-for="t in thresholds" :key="t.key">
              <label class="field-label flex items-center gap-1.5">
                {{ t.label }}
                <el-tooltip :content="t.hint" placement="top">
                  <el-icon class="text-ink-3 hover:text-board-600 cursor-help"><QuestionFilled /></el-icon>
                </el-tooltip>
              </label>
              <input v-model.number="cfg[t.key]" type="number" step="0.01" class="field num" />
            </div>
          </div>

          <div class="pt-4 border-t border-line-soft">
            <div class="field-label">状态机参数</div>
            <div class="grid grid-cols-2 gap-x-6 gap-y-2">
              <label v-for="it in stateParams" :key="it.key" class="flex items-center justify-between gap-3 text-[13px]">
                <span class="text-ink-2">{{ it.label }}</span>
                <input v-model.number="cfg[it.key]" type="number" step="0.05" class="field-num" />
              </label>
            </div>
          </div>

          <div class="rounded-panel border border-ochre-200 bg-ochre-50 p-4">
            <div class="text-[13px] font-semibold text-ochre-700">阈值依赖机位</div>
            <p class="text-[12px] text-ochre-700 mt-1 leading-relaxed">
              深度修正系数与三个角度门限是在特定教室、特定机位下标定得到的。
              换教室或移动机位后必须重新执行 <code class="font-mono">python -m huicha.cli calib</code> 重新标定，
              否则判定结果不可复现、也不能用于实际管理流程。
            </p>
            <div class="text-[12px] text-ochre-700 mt-2">
              当前标定状态：<span class="font-semibold">{{ calibrationStatus }}</span>
            </div>
          </div>
        </div>
      </section>
    </div>

    <!-- 行为模型开关 -->
    <section class="panel">
      <div class="panel-head">
        <h2 class="panel-title">行为模型</h2>
        <span class="panel-hint">对应 configs/behavior.yaml · 切换即时生效并持久化</span>
      </div>
      <div class="panel-body space-y-4">
        <div class="flex items-center justify-between gap-4">
          <div>
            <div class="text-[14px] font-semibold text-ink">12 类实验模型（并行输出）</div>
            <p class="text-[12px] text-ink-2 mt-1 leading-relaxed">
              开启：3 类主模型照常输出，12 类实验模型同时预测，结果与主模型合并展示（界面不区分来源）；
              关闭：实验模型停止推理，界面回到仅 3 类。主模型输出不受此开关影响。
            </p>
          </div>
          <el-switch v-model="expEnabled" :disabled="expBusy || !backendOnline"
                     :loading="expBusy" @change="toggleExperiment" />
        </div>
        <div v-if="expEnabled && !expReady" class="text-[12px] text-cinnabar-600">
          实验权重未就绪（weights/behavior_experiment12.npz 缺失），开关虽开启但不会有实验输出。
        </div>
        <div class="rounded-panel border border-ochre-200 bg-ochre-50 p-4">
          <div class="text-[13px] font-semibold text-ochre-700">精度限定（必读）</div>
          <p class="text-[12px] text-ochre-700 mt-1 leading-relaxed">
            实验模型由跨场景近似标签与姿态规则派生的<strong>代理标签</strong>训练，
            混合划分 test macro-F1 ≈ {{ expMacroF1 }}，伸懒腰、举右手低等类别精度很低，
            <strong>未达部署精度</strong>，结果不能外推为真实课堂水平，仅供实验对比。
            界面已将两路结果合并展示、不再单独标注，此披露仅限本设置页，请勿用于实际管理判断。
          </p>
        </div>
      </div>
    </section>

    <!-- 隶属度矩阵 -->
    <section class="panel">
      <div class="panel-head">
        <h2 class="panel-title">专注度隶属度矩阵</h2>
        <span class="tag">4 × 4</span>
        <span class="panel-hint">行=表情，列=优良中差；对应 configs/attention.yaml</span>
      </div>
      <div class="panel-body overflow-x-auto">
        <table class="w-full text-[13px] border-separate" style="border-spacing:0 6px">
          <thead>
            <tr class="text-[12px] text-ink-2">
              <th class="text-left font-medium w-32 pb-1">表情 \ 等级</th>
              <th class="font-medium pb-1">优</th>
              <th class="font-medium pb-1">良</th>
              <th class="font-medium pb-1">中</th>
              <th class="font-medium pb-1">差</th>
              <th class="font-medium pb-1 pl-6">几何判据</th>
            </tr>
          </thead>
          <tbody>
            <tr v-for="(row, i) in matrix" :key="i">
              <td class="text-[13px] font-medium text-ink">{{ row.name }}</td>
              <td v-for="(v, j) in row.values" :key="j" class="pr-2">
                <input v-model.number="row.values[j]" type="number" step="0.05" min="0" max="1" class="field-num" />
              </td>
              <td class="pl-6 text-[12px] text-ink-2">{{ row.rule }}</td>
            </tr>
          </tbody>
        </table>
        <p class="text-[12px] text-ink-3 mt-4 leading-relaxed">
          四种模糊合成算子（M(Λ,V)、M(Λ,+)、M(*,V)、M(*,+)）并行计算后，
          按结果方差最大自动择优 —— 算子选择不写死，由数据分布决定。
        </p>
        <div class="mt-3 rounded-panel border border-line bg-paper px-4 py-3">
          <div class="text-[13px] font-semibold text-ink">隶属度矩阵的保存方式</div>
          <p class="text-[12px] text-ink-2 mt-1 leading-relaxed">
            后端 <code class="font-mono">POST /api/config</code> 只接受标定阈值字段，
            隶属度矩阵（<code class="font-mono">membership</code>）写在
            <code class="font-mono">configs/attention.yaml</code>，由标定脚本维护。
            因此这里编辑的数值不会随「保存配置」写回后端，
            需要修改时请直接编辑 <code class="font-mono">configs/attention.yaml</code> 后重启后端。
          </p>
        </div>
      </div>
    </section>

    <!-- 系统信息 -->
    <section class="panel">
      <div class="panel-head">
        <h2 class="panel-title">系统信息</h2>
        <span class="panel-hint">运行环境与依赖版本</span>
      </div>
      <div class="panel-body">
        <dl class="grid gap-x-8 gap-y-3 sm:grid-cols-2 lg:grid-cols-3">
          <div v-for="i in sysinfo" :key="i.label" class="flex items-baseline justify-between gap-3 border-b border-line-soft pb-2">
            <dt class="text-[12px] text-ink-2">{{ i.label }}</dt>
            <dd class="text-[13px] font-medium text-ink text-right">{{ i.value }}</dd>
          </div>
        </dl>
      </div>
    </section>
  </div>
</template>

<script setup>
import { computed, onMounted, reactive, ref } from 'vue'
import { ElMessage } from 'element-plus'
import { QuestionFilled, Warning } from '@element-plus/icons-vue'
import PageHeader from '../components/PageHeader.vue'
import { config } from '../data/config'
import { getConfig, setConfig, getBehaviorModel, setBehaviorModel } from '../api/api'
import { store } from '../data/store'

/* 直接绑定全局 config —— 改这里的阈值，画面高亮与事件判定立刻同步生效 */
const cfg = config

const busy = ref(false)
const backendOnline = ref(false)

/**
 * ★ 后端支持的阈值字段（后端 set_config 的 mapping 白名单）。
 *   只提交这些字段，后端才会真正写进 configs/calib.yaml。
 */
const SAVABLE = [
  'gazeGate', 'peepGate', 'attentionGate', 'lowDuration', 'depthCorrection',
  'smoothAlpha', 'maxIncrement', 'reidTimeout'
]

const intervals = [
  { key: 'intervalKeypoint', label: '检测 + 姿态推理' },
  { key: 'intervalAssessment', label: '姿态 / 专注度评估' }
]
const thresholds = [
  { key: 'gazeGate', label: '视线偏转门限（°）', hint: '超过则判定注意力转向他处' },
  { key: 'peepGate', label: '俯仰角门限（°）', hint: '低于则判定低头异常' },
  { key: 'attentionGate', label: '专注度告警门限', hint: '专注度综合分低于此值计入持续低专注度' },
  { key: 'lowDuration', label: '持续时长（秒）', hint: '低于门限持续超过该时长才告警' },
  { key: 'depthCorrection', label: '深度修正系数', hint: '换机位必须重新标定' }
]
const stateParams = [
  { key: 'smoothAlpha', label: '指数平滑系数' },
  { key: 'maxIncrement', label: '单次限幅（秒）' },
  { key: 'reidTimeout', label: 'ID 超时清零（秒）' }
]

/* 隶属度矩阵：只读展示（后端 /api/config 不接受 membership 写入） */
const matrix = reactive([
  { name: '自然', values: [0.7, 0.3, 0.1, 0], rule: '嘴未张开且 |斜率| < 0.3' },
  { name: '愉悦', values: [0.1, 0.1, 0.3, 0.5], rule: '嘴张开 ≥ 0.04 且嘴角比例 ≥ 0.55' },
  { name: '困惑', values: [0.8, 0.1, 0.1, 0], rule: '嘴未张开且 |斜率| ≥ 0.3' },
  { name: '惊讶', values: [0.1, 0.1, 0.4, 0.4], rule: '嘴张开 ≥ 0.04 且嘴角比例 < 0.55' }
])

const calibrationStatus = computed(() => cfg.calibrationStatus || 'PENDING')

/* 12 类实验模型开关：默认开；真源在后端 behavior.yaml */
const expEnabled = ref(true)
const expBusy = ref(false)
const expReady = ref(false)
const expMacroF1 = ref('0.51')

async function loadExperimentFlag () {
  try {
    const { data } = await getBehaviorModel()
    expEnabled.value = Boolean(data.enabled)
    expReady.value = Boolean(data.ready)
    if (data.test_macro_f1 != null) expMacroF1.value = String(data.test_macro_f1)
    store.experiment12Enabled = expEnabled.value
    store.behaviorExpReady = expReady.value
  } catch (e) {
    console.error('[settings] 读取行为模型开关失败：' + e.message)
  }
}

async function toggleExperiment (val) {
  if (expBusy.value) return
  expBusy.value = true
  try {
    const { data } = await setBehaviorModel(val)
    expEnabled.value = Boolean(data.enabled)
    expReady.value = Boolean(data.ready)
    store.experiment12Enabled = expEnabled.value
    store.behaviorExpReady = expReady.value
    if (!expEnabled.value) store.behCountExp = null
    ElMessage.success(expEnabled.value
      ? '已开启：3 类主模型 + 12 类实验模型并行输出'
      : '已关闭：仅 3 类主模型输出')
  } catch (e) {
    expEnabled.value = !val   // 回滚，保持与后端一致
    ElMessage.error('切换失败：' + e.message)
  } finally {
    expBusy.value = false
  }
}

const sysinfo = computed(() => [
  { label: '前端', value: 'Vue 3.4 + Tailwind 3.4 + Element Plus 2.5' },
  { label: '后端', value: 'FastAPI + Uvicorn（无数据库，阈值落 configs/calib.yaml）' },
  { label: '推理引擎', value: 'ONNX Runtime（CPU 已验证）' },
  { label: '感知模型', value: 'YOLOX-tiny + RTMW-DW-L-M' },
  { label: '关键点', value: '项目自定义 136 点（非标准 Halpe 排列）' },
  { label: '行为类别', value: '3 类主模型常开；12 类实验模型默认并行输出（代理标签，未达部署精度，可在上方开关关闭）' },
  { label: '注意力判定', value: '几何输出，阈值 PENDING' },
  { label: '身份处理', value: '匿名模式，跳过人脸识别与活体' },
  { label: '采集分辨率', value: '1920 × 1080 @30fps，10 帧抽 1' },
  { label: '数据通道', value: '本机处理，不上传' }
])

/**
 * 从后端拉当前配置，覆盖表单
 * ★ 不依赖 config.js 的本地默认值 —— 后端才是真源
 */
async function loadFromBackend () {
  try {
    const { data } = await getConfig()
    if (data && typeof data === 'object') {
      Object.keys(data).forEach(k => {
        if (data[k] !== null && data[k] !== undefined) cfg[k] = data[k]
      })
      backendOnline.value = true
      ElMessage.success('已从后端加载当前配置')
      return true
    }
    backendOnline.value = false
    return false
  } catch (e) {
    backendOnline.value = false
    console.error('[settings] 加载配置失败：' + e.message)
    ElMessage.error('加载配置失败：' + e.message)
    return false
  }
}

onMounted(async () => {
  await loadFromBackend()
  await loadExperimentFlag()
})

/** 保存：只提交后端认识的阈值字段 */
async function save () {
  if (busy.value) return
  busy.value = true
  try {
    const payload = {}
    SAVABLE.forEach(k => { if (cfg[k] !== undefined) payload[k] = cfg[k] })
    const { data } = await setConfig(payload)
    backendOnline.value = true
    // 后端返回 updated（后端内部 snake_case 键名），把新值同步回 config
    if (data && data.updated) {
      const back = {}
      Object.keys(data.updated).forEach(k => {
        const camel = k.split('.').pop()
        back[camel] = data.updated[k]
      })
      Object.assign(cfg, back)
    }
    ElMessage.success('配置已保存')
  } catch (e) {
    backendOnline.value = false
    console.error('[settings] 保存失败：' + e.message)
    ElMessage.error('保存失败：' + e.message)
  } finally {
    busy.value = false
  }
}

/** 恢复默认：重新从后端拉当前真值（而不是本地硬编码快照） */
async function reset () {
  if (busy.value) return
  busy.value = true
  try {
    const ok = await loadFromBackend()
    if (ok) ElMessage.success('已恢复为后端当前配置')
    else ElMessage.error('恢复失败：后端不可达，无法获取当前配置')
  } finally {
    busy.value = false
  }
}
</script>
