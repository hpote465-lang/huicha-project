<template>
  <div class="space-y-6">
    <PageHeader title="隐私与数据" subtitle="系统只输出人数、临时轨迹和聚合行为，不建立学生身份库" />

    <div class="stat-row grid-cols-2 lg:grid-cols-4">
      <div v-for="c in cards" :key="c.label" class="stat">
        <div class="stat-label">{{ c.label }}</div>
        <div class="mt-1.5 text-[20px] leading-none font-medium text-ink">{{ c.value }}</div>
      </div>
    </div>

    <section class="panel">
      <div class="panel-head">
        <h2 class="panel-title">数据处理边界</h2>
        <span class="panel-hint">当前匿名模式的实际行为</span>
      </div>
      <dl class="divide-y divide-line-soft">
        <div v-for="r in rules" :key="r.title"
             class="grid gap-1 sm:gap-6 px-5 py-4 sm:grid-cols-[180px_1fr]">
          <dt class="text-[14px] font-medium text-ink">{{ r.title }}</dt>
          <dd class="text-[13px] text-ink-2 leading-relaxed">{{ r.text }}</dd>
        </div>
      </dl>
    </section>

    <section class="panel">
      <div class="panel-head">
        <h2 class="panel-title">当前会话</h2>
      </div>
      <div class="panel-body grid sm:grid-cols-3 gap-5">
        <div>
          <div class="text-[12px] text-ink-2">真实感知后端</div>
          <div class="num text-[15px] font-medium text-ink mt-1">{{ store.backend || 'rtmw_onnx' }}</div>
        </div>
        <div>
          <div class="text-[12px] text-ink-2">匿名临时轨迹</div>
          <div class="num text-[15px] font-medium text-ink mt-1">{{ store.people.length }} 条</div>
        </div>
        <div>
          <div class="text-[12px] text-ink-2">身份识别</div>
          <div class="text-[15px] font-medium text-board-700 mt-1">已跳过</div>
        </div>
      </div>
    </section>

    <section class="panel">
      <div class="panel-head">
        <h2 class="panel-title">匿名历史会话</h2>
        <span class="panel-hint">停止或视频结束后自动保存；只含聚合统计，不含图像与姓名</span>
        <button type="button" class="btn btn-line btn-sm ml-auto" :disabled="loading" @click="refresh">
          {{ loading ? '读取中…' : '刷新' }}
        </button>
      </div>
      <div v-if="loadError" class="mx-5 mt-4 rounded-panel border border-ochre-200 bg-ochre-50 px-4 py-3 text-[13px] text-ochre-700">
        {{ loadError }}
      </div>
      <div class="panel-body overflow-x-auto">
        <table v-if="sessions.length" class="w-full min-w-[760px] text-[13px]">
          <thead>
            <tr class="text-left text-[12px] text-ink-2 border-b border-line">
              <th class="font-medium pb-3">开始时间</th>
              <th class="font-medium pb-3">来源</th>
              <th class="font-medium pb-3">处理帧</th>
              <th class="font-medium pb-3">人数 中位 / 最大</th>
              <th class="font-medium pb-3">临时轨迹</th>
              <th class="font-medium pb-3">行为计数</th>
              <th class="font-medium pb-3 text-right">操作</th>
            </tr>
          </thead>
          <tbody>
            <tr v-for="s in sessions" :key="s.id" class="border-b border-line-soft last:border-0">
              <td class="py-3 num">{{ formatTime(s.started_at) }}</td>
              <td class="py-3">{{ sourceLabel(s.source) }}</td>
              <td class="py-3 num">{{ s.frames }}</td>
              <td class="py-3 num">{{ s.present?.median ?? 0 }} / {{ s.present?.max ?? 0 }}</td>
              <td class="py-3 num">{{ s.present?.unique_tracks ?? 0 }}</td>
              <td class="py-3 text-ink-2">{{ behaviorText(s.behaviors) }}</td>
              <td class="py-3 text-right whitespace-nowrap">
                <button type="button" class="btn btn-line btn-sm" @click="showDetail(s.id)">查看</button>
                <button type="button" class="btn btn-line btn-sm ml-2" @click="removeSession(s.id)">删除</button>
              </td>
            </tr>
          </tbody>
        </table>
        <div v-else-if="!loading" class="py-8 text-center text-[13px] text-ink-3">
          暂无历史会话。启动真实视频后点击“停止”，或等待视频处理结束，即可在这里查看汇总。
        </div>
      </div>

      <div v-if="detail" class="border-t border-line px-5 py-5">
        <div class="flex flex-wrap items-center gap-3">
          <h3 class="text-[14px] font-semibold text-ink">会话 {{ detail.id }}</h3>
          <span class="tag">{{ detail.backend }}</span>
          <span class="text-[12px] text-ochre-700">专注度未标定，仅作算法输出展示</span>
          <button type="button" class="btn btn-line btn-sm ml-auto" @click="detail = null">收起</button>
        </div>
        <div class="grid grid-cols-2 md:grid-cols-4 gap-4 mt-4">
          <div><div class="stat-label">处理帧数</div><div class="num mt-1">{{ detail.frames }}</div></div>
          <div><div class="stat-label">处理速度</div><div class="num mt-1">{{ detail.processed_fps }} 帧/s</div></div>
          <div><div class="stat-label">视频时间轴</div><div class="num mt-1">{{ detail.stream_time_s }} 秒</div></div>
          <div><div class="stat-label">专注度样本</div><div class="num mt-1">{{ detail.attention?.samples ?? 0 }}</div></div>
        </div>
        <div class="mt-5 overflow-x-auto">
          <table class="w-full min-w-[520px] text-[13px]">
            <thead><tr class="text-left text-[12px] text-ink-2 border-b border-line">
              <th class="font-medium pb-2">临时轨迹</th><th class="font-medium pb-2">观测帧数</th>
              <th class="font-medium pb-2">平均专注度（未标定）</th>
            </tr></thead>
            <tbody><tr v-for="p in detail.attendance || []" :key="p.track_id" class="border-b border-line-soft last:border-0">
              <td class="py-2.5 num">{{ p.track_id }}</td><td class="py-2.5 num">{{ p.frames }}</td>
              <td class="py-2.5 num">{{ p.attention_avg }}</td>
            </tr></tbody>
          </table>
        </div>
        <p class="text-[12px] text-ink-3 mt-4">ID 只在当次会话内有效；不同会话中的 ID-01 不表示同一个人。</p>
      </div>
    </section>
  </div>
</template>

<script setup>
import { onMounted, ref } from 'vue'
import PageHeader from '../components/PageHeader.vue'
import { store } from '../data/store'
import { deleteSession, getSession, getSessions } from '../api/api'

const cards = [
  { label: '匿名处理', value: '始终开启' },
  { label: '学生身份库', value: '0 个身份' },
  { label: '人脸身份照片', value: '不采集' },
  { label: '临时轨迹范围', value: '当前视频' }
]
const rules = [
  { title: '不识别“是谁”', text: '人体检测和姿态只回答“有多少人、在做什么”，匿名模式会跳过人脸身份识别。' },
  { title: '不使用姓名', text: '看板、行为统计、告警与导出均使用 ID-01 等临时轨迹编号，不显示真实姓名。' },
  { title: '不上传身份数据', text: '视频与模型在本机执行。公开样本仅用于功能验证，不作为真实学生画像。' },
  { title: '指标边界可见', text: '当前仅三类行为；专注度阈值未标定，页面持续披露，不能用于处分或考核。' },
  { title: '历史汇总可删除', text: '会话结束只保存人数、行为计数与 ID 级观测统计；不保存帧图像、骨架或身份特征，可在下方单独删除。' }
]

const sessions = ref([])
const detail = ref(null)
const loading = ref(false)
const loadError = ref('')

async function refresh () {
  loading.value = true
  loadError.value = ''
  try {
    const { data } = await getSessions()
    sessions.value = data.sessions || []
  } catch (e) {
    loadError.value = e.message
  } finally {
    loading.value = false
  }
}

async function showDetail (id) {
  loadError.value = ''
  try {
    const { data } = await getSession(id)
    detail.value = data
  } catch (e) {
    loadError.value = e.message
  }
}

async function removeSession (id) {
  if (!window.confirm(`确定删除匿名会话 ${id} 的汇总记录吗？此操作不可撤销。`)) return
  loadError.value = ''
  try {
    await deleteSession(id)
    if (detail.value?.id === id) detail.value = null
    await refresh()
  } catch (e) {
    loadError.value = e.message
  }
}

function formatTime (seconds) {
  if (!seconds) return '—'
  return new Date(seconds * 1000).toLocaleString('zh-CN', { hour12: false })
}

function sourceLabel (source) {
  return { upload: '视频文件', camera: '摄像头', mock: '视频文件' }[source] || source || '—'
}

function behaviorText (behaviors) {
  if (!behaviors?.length) return '—'
  return behaviors.map(b => `${b.label} ${b.count}`).join('；')
}

onMounted(refresh)
</script>
