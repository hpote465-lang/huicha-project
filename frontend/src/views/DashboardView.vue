<template>
  <div class="space-y-6">
    <PageHeader title="实时看板" subtitle="匿名人数统计 · 真实姿态估计 · 3 类主模型 + 12 类实验并行（可在设置关闭）">
      <template #actions>
        <span class="num text-[13px] text-ink-2 mr-1">{{ clock }}</span>
        <button class="btn btn-line" :disabled="busy" @click="camera">使用摄像头</button>
        <button class="btn btn-solid" :disabled="busy" @click="start">重播真实视频</button>
        <button class="btn btn-line" @click="exportCsv">
          <el-icon><Download /></el-icon>导出报表
        </button>
      </template>
    </PageHeader>

    <div class="stat-row grid-cols-2 md:grid-cols-3 xl:grid-cols-6">
      <div v-for="s in stats" :key="s.label" class="stat">
        <div class="stat-label">{{ s.label }}</div>
        <div class="stat-value">{{ s.value }}<span v-if="s.unit" class="stat-unit">{{ s.unit }}</span></div>
      </div>
    </div>

    <AlertBanner />

    <div class="grid grid-cols-1 xl:grid-cols-[minmax(0,1.62fr)_minmax(340px,1fr)] gap-6 items-start">
      <div class="space-y-6"><LiveView /><AttentionChart /></div>
      <div class="space-y-6">
        <AttentionGauge />
        <BehaviorBars mode="instant" />
        <BehaviorBars v-if="store.experiment12Enabled" mode="instant" source="exp" />
        <ActivityFeed />
      </div>
    </div>

    <section class="panel">
      <div class="panel-head">
        <h2 class="panel-title">匿名到课统计</h2>
        <span class="tag tag-ok">当前 {{ present }} 人</span>
        <router-link to="/roster" class="panel-hint hover:text-board-700">查看聚合统计</router-link>
      </div>
      <div class="panel-body">
        <div v-if="people.length" class="flex flex-wrap gap-2">
          <span v-for="p in people" :key="p.track_id"
                class="inline-flex items-center gap-2 h-7 px-2.5 rounded-ctl border border-line text-[12px]">
            <i class="w-2 h-2 rounded-[2px]" :style="{ background: behaviorColor(p.behavior) }"></i>
            <span class="num font-medium text-ink">{{ p.track_id }}</span>
            <span class="text-ink-2">{{ behaviorName(p.behavior) }}</span>
          </span>
        </div>
        <p v-else class="text-[13px] text-ink-3">启动真实视频后显示匿名轨迹编号。</p>
      </div>
    </section>
  </div>
</template>

<script setup>
import { computed, onMounted, onUnmounted, ref } from 'vue'
import { ElMessage } from 'element-plus'
import { Download } from '@element-plus/icons-vue'
import { store, startRealVideo, avgAttention, resetRealtime } from '../data/store'
import { startCamera, downloadCsv } from '../api/api'
import { BEHAVIORS, BEHAVIOR_COLORS, BEHAVIOR_FALLBACK } from '../data/constants'
import PageHeader from '../components/PageHeader.vue'
import LiveView from '../components/LiveView.vue'
import AttentionGauge from '../components/AttentionGauge.vue'
import AttentionChart from '../components/AttentionChart.vue'
import BehaviorBars from '../components/BehaviorBars.vue'
import ActivityFeed from '../components/ActivityFeed.vue'
import AlertBanner from '../components/AlertBanner.vue'

const busy = ref(false)
const people = computed(() => store.people.filter(p => p.present))
const present = computed(() => people.value.length)
const count = id => people.value.filter(p => p.behavior === id).length
const behaviorName = id => BEHAVIORS[id] || '未知'
const behaviorColor = id => BEHAVIOR_COLORS[id] || BEHAVIOR_FALLBACK
const stats = computed(() => [
  { value: present.value, unit: '人', label: '当前人数' },
  { value: (avgAttention.value * 100).toFixed(1), unit: '分', label: '专注度（未标定）' },
  { value: count(1), unit: '人', label: '低头写字' },
  { value: count(7), unit: '人', label: '起立' },
  { value: count(8), unit: '人', label: '抬手' },
  { value: store.fps.toFixed(1), unit: 'FPS', label: '管线帧率' }
])
const now = ref(new Date())
let timer
const clock = computed(() => now.value.toLocaleTimeString('zh-CN', { hour12: false }))
onMounted(() => { timer = setInterval(() => { now.value = new Date() }, 1000) })
onUnmounted(() => clearInterval(timer))
async function start () {
  busy.value = true
  try { await startRealVideo() } catch (e) { ElMessage.error(e.message) } finally { busy.value = false }
}
async function camera () {
  busy.value = true
  try { resetRealtime(); await startCamera(0); store.running = true; store.source = 'camera' } catch (e) { ElMessage.error(e.message) } finally { busy.value = false }
}
function exportCsv () { downloadCsv('/api/report.csv', '慧察_匿名实时报表.csv') }
</script>
