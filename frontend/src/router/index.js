import { createRouter, createWebHistory } from 'vue-router'

export const routes = [
  { path: '/', name: 'dashboard',
    component: () => import('../views/DashboardView.vue'),
    meta: { title: '实时看板', icon: 'Monitor' } },
  { path: '/behavior', name: 'behavior',
    component: () => import('../views/BehaviorStatsView.vue'),
    meta: { title: '行为统计', icon: 'DataAnalysis' } },
  { path: '/attention', name: 'attention',
    component: () => import('../views/AttentionAnalysisView.vue'),
    meta: { title: '注意力分析', icon: 'TrendCharts' } },
  { path: '/roster', name: 'roster',
    component: () => import('../views/RosterView.vue'),
    meta: { title: '匿名到课统计', icon: 'User' } },
  { path: '/facebank', name: 'facebank',
    component: () => import('../views/FacebankView.vue'),
    meta: { title: '隐私与数据', icon: 'FolderOpened' } },
  { path: '/settings', name: 'settings',
    component: () => import('../views/SettingsView.vue'),
    meta: { title: '系统设置', icon: 'Setting' } },
  { path: '/:pathMatch(.*)*', redirect: '/' }
]

/** 供导航栏使用：只含有 meta 的业务路由（排除 404 兜底） */
export const navRoutes = routes.filter(r => r.meta && r.meta.title)

const router = createRouter({
  history: createWebHistory(),
  routes
})

router.afterEach(to => {
  const t = to.meta && to.meta.title
  document.title = t ? `慧察 · ${t}` : '慧察 · 课堂行为智能感知平台'
})

export default router
