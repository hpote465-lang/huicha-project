<template>
  <div class="space-y-6">
    <PageHeader title="匿名到课统计" subtitle="只统计人体目标、观测帧数与聚合指标，不读取人脸库，不推断身份">
      <template #actions>
        <button class="btn btn-line" @click="load"><el-icon><Refresh /></el-icon>刷新</button>
      </template>
    </PageHeader>

    <div class="stat-row grid-cols-2 lg:grid-cols-4">
      <div v-for="s in summary" :key="s.label" class="stat">
        <div class="stat-label">{{ s.label }}</div>
        <div class="stat-value">{{ s.value }}<span class="stat-unit">{{ s.unit }}</span></div>
        <div class="stat-note">{{ s.hint }}</div>
      </div>
    </div>

    <section class="panel">
      <div class="panel-head">
        <h2 class="panel-title">匿名轨迹观测</h2>
        <span class="tag">{{ rows.length }} 条临时轨迹</span>
        <button class="btn btn-line btn-sm ml-auto" @click="exportRows">导出匿名 CSV</button>
      </div>

      <div class="overflow-x-auto">
        <div class="min-w-[600px]">
          <div class="tbl-head" style="grid-template-columns:140px 120px 160px 1fr">
            <span>临时轨迹</span><span>观测帧数</span><span>平均专注度*</span><span>当前三类行为</span>
          </div>
          <div v-for="r in rows" :key="r.track_id" class="tbl-row" style="grid-template-columns:140px 120px 160px 1fr">
            <span class="num font-medium text-ink">{{ r.track_id }}</span>
            <span class="num text-ink">{{ r.frames }}</span>
            <span class="num text-ink">{{ r.attention_avg.toFixed(3) }}</span>
            <span class="text-ink-2">{{ currentBehavior(r.track_id) }}</span>
          </div>
        </div>
      </div>
      <p v-if="!rows.length" class="panel-body py-12 text-center text-[13px] text-ink-3">
        暂无真实轨迹。启动课堂视频后自动生成。
      </p>

      <div class="px-5 py-3 border-t border-line-soft">
        <p class="note-red">
          * 专注度阈值尚未完成本教室标定；ID 仅用于当前视频跟踪，视频切换后可重用。
        </p>
      </div>
    </section>
  </div>
</template>

<script setup>
import { computed, onMounted, ref } from 'vue'
import { Refresh } from '@element-plus/icons-vue'
import PageHeader from '../components/PageHeader.vue'
import { store, avgAttention } from '../data/store'
import { getAttendance, saveCsvText } from '../api/api'
import { BEHAVIORS } from '../data/constants'

const attendance = ref([])
const rows = computed(() => attendance.value)
const currentFrames = computed(() => store.frame)
const summary = computed(() => [
  { label: '当前真实人数', value: store.people.filter(p => p.present).length, unit: '人', hint: '来自人体检测，不是身份识别' },
  { label: '累计匿名轨迹', value: rows.value.length, unit: '条', hint: '仅当前视频会话有效' },
  { label: '已处理采样帧', value: currentFrames.value, unit: '帧', hint: '抽帧后的实际推理帧数' },
  { label: '平均专注度*', value: (avgAttention.value * 100).toFixed(1), unit: '分', hint: '未标定，不作为管理依据' }
])
async function load () { try { const { data } = await getAttendance(); attendance.value = data.attendance || [] } catch (e) { console.error(e) } }
onMounted(load)
setInterval(load, 3000)
function currentBehavior (tid) { const p = store.people.find(x => x.track_id === tid); return p ? BEHAVIORS[p.behavior] : '当前未出现' }
function exportRows () {
  const head = '临时轨迹,观测帧数,平均专注度_未标定\n'
  saveCsvText(head + rows.value.map(r => `${r.track_id},${r.frames},${r.attention_avg}`).join('\n'), '慧察_匿名到课统计.csv')
}
</script>
