import streamlit as st
import simpy
import random
import pandas as pd
import numpy as np
import altair as alt

class Config:
    def __init__(self, weather='Sunny', traffic='Low'):
        self.BATTERY_CAPACITY = 100.0
        self.MAX_SPEED_KMH = 60.0
        self.MAX_SPEED_MPS = self.MAX_SPEED_KMH / 3.6 
        
        self.ACCELERATION = 2.5
        self.BRAKING_POWER = 4.5
        self.EMERGENCY_BRAKE = 9.0
        self.BASE_CONSUMPTION = 0.4
        
        self.weather = weather
        if weather == 'Rainy/Foggy':
            self.SENSOR_NOISE_STD = 15.0
            self.FRICTION_COEFF = 0.6
        else:
            self.SENSOR_NOISE_STD = 0.8
            self.FRICTION_COEFF = 1.0

        self.traffic = traffic
        if traffic == 'High (Rush Hour)':
            self.OBSTACLE_PROBABILITY = 0.3
        else:
            self.OBSTACLE_PROBABILITY = 0.04

class AutonomousVehicle:
    def __init__(self, env, config, route_length_km):
        self.env = env
        self.cfg = config
        self.route_length_m = route_length_km * 1000
        
        self.position = 0.0      
        self.speed = 0.0         
        self.battery = self.cfg.BATTERY_CAPACITY
        self.hard_brakes = 0
        self.collisions = 0
        self.history = []        
        
        self.action = env.process(self.control_loop())

    def get_sensor_reading(self, real_distance):
        if real_distance == float('inf'):
            return 200.0
        noise = random.gauss(0, self.cfg.SENSOR_NOISE_STD)
        return max(0.0, real_distance + noise)

    def control_loop(self):
        dt = 0.5
        while self.position < self.route_length_m and self.battery > 0:
            real_dist = float('inf')
            if random.random() < self.cfg.OBSTACLE_PROBABILITY:
                real_dist = random.uniform(20.0, 150.0)

            sensor_dist = self.get_sensor_reading(real_dist)
            
            safe_dist = (self.speed**2)/(2*self.cfg.BRAKING_POWER*self.cfg.FRICTION_COEFF) + 25.0
            
            acceleration = 0.0
            status = "Cruising"

            if sensor_dist < safe_dist:
                status = "Braking"
                if sensor_dist < safe_dist / 2.0:
                    status = "EmergencyStop"
                    if self.speed > 5.0: self.hard_brakes += 1
                    decel = self.cfg.EMERGENCY_BRAKE * self.cfg.FRICTION_COEFF
                else:
                    decel = self.cfg.BRAKING_POWER * self.cfg.FRICTION_COEFF
                acceleration = -decel
                
                if real_dist < 2.0 and self.speed > 1.0:
                    self.collisions += 1
                    self.speed = 0
            else:
                if self.speed < self.cfg.MAX_SPEED_MPS:
                    status = "Accelerating"
                    accel = self.cfg.ACCELERATION * min(1.0, self.cfg.FRICTION_COEFF + 0.1)
                    acceleration = accel
                else:
                    status = "Cruising"
                    acceleration = 0.0

            self.speed = max(0.0, self.speed + acceleration * dt)
            dist_step = self.speed * dt
            self.position += dist_step
            
            cons_factor = 1.0 + (self.speed/self.cfg.MAX_SPEED_MPS)**2 + (2.0 if acceleration > 0 else 0)
            e_spent = (dist_step/1000.0) * self.cfg.BASE_CONSUMPTION * cons_factor
            self.battery -= e_spent
            
            self.history.append({
                'Time': self.env.now,
                'Speed (km/h)': self.speed * 3.6,
                'Position (km)': self.position / 1000.0,
                'Battery (%)': self.battery,
                'Sensor Dist (m)': min(sensor_dist, 200),
                'Real Dist (m)': min(real_dist, 200),
                'Status': status
            })
            yield self.env.timeout(dt)

def run_single_simulation(weather, traffic, dist):
    env = simpy.Environment()
    cfg = Config(weather, traffic)
    av = AutonomousVehicle(env, cfg, dist)
    env.run(until=3600*2) 
    return pd.DataFrame(av.history), av

st.set_page_config(page_title="AV Simulation", layout="wide", page_icon="🚘")

st.title("🚘 Моделирование системы управления автономного автомобиля")
st.markdown("---")

with st.sidebar:
    st.header("⚙️ Параметры модели")
    
    st.subheader("Внешняя среда")
    w_in = st.selectbox("Погодные условия", ['Sunny', 'Rainy/Foggy'], index=0)
    t_in = st.selectbox("Плотность трафика", ['Low', 'High (Rush Hour)'], index=0)
    
    st.subheader("Маршрут")
    d_in = st.slider("Длина пути (км)", 5, 50, 10)
    
    st.divider()
    mode = st.radio("Режим работы", [
        "Одиночный эксперимент", 
        "Сравнительный анализ (Трафик)",
        "Анализ влияния погоды"
    ])

if mode == "Одиночный эксперимент":
    if st.button("🚀 Запустить симуляцию", type="primary"):
        with st.spinner("Выполняется расчет физической модели..."):
            df, agent = run_single_simulation(w_in, t_in, d_in)
        
        st.subheader("Ключевые показатели эффективности (KPI)")
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("⏱ Время в пути", f"{int(df['Time'].iloc[-1])} сек")
        c2.metric("🚀 Ср. скорость", f"{df['Speed (km/h)'].mean():.1f} км/ч")
        c3.metric("🔋 Остаток заряда", f"{df['Battery (%)'].iloc[-1]:.1f}%", 
                  delta=f"{df['Battery (%)'].iloc[-1] - 100:.1f}%")
        c4.metric("⚠️ Экстренные торможения", agent.hard_brakes, 
                  delta_color="inverse", delta=agent.hard_brakes)
        
        if agent.collisions > 0:
            st.error(f"🛑 Внимание! Зафиксировано столкновений: {agent.collisions}")

        st.subheader("📈 Динамика движения")
        speed_chart = alt.Chart(df).mark_line(interpolate='basis').encode(
            x=alt.X('Time', title='Время (сек)'),
            y=alt.Y('Speed (km/h)', title='Скорость (км/ч)'),
            color=alt.value('#1f77b4'),
            tooltip=['Time', 'Speed (km/h)', 'Status']
        ).properties(title='Профиль скорости', height=300).interactive()
        st.altair_chart(speed_chart, use_container_width=True)

        st.subheader("📡 Работа сенсоров")
        base = alt.Chart(df).encode(x=alt.X('Time', title='Время (сек)'))
        line_real = base.mark_line(strokeDash=[5, 5], opacity=0.6).encode(
            y=alt.Y('Real Dist (m)', title='Дистанция (м)'), color=alt.value('green'))
        line_sensor = base.mark_line(opacity=0.8).encode(
            y=alt.Y('Sensor Dist (m)', title='Дистанция (м)'), color=alt.value('red'),
            tooltip=['Time', 'Sensor Dist (m)'])
        st.altair_chart((line_real + line_sensor).properties(height=300).interactive(), use_container_width=True)

        c_left, c_right = st.columns(2)
        with c_left:
            st.markdown("#### 🔋 Расход энергии")
            st.altair_chart(alt.Chart(df).mark_area(line={'color':'darkgreen'}, color=alt.Gradient(
                gradient='linear', stops=[alt.GradientStop(color='white', offset=0), alt.GradientStop(color='darkgreen', offset=1)],
                x1=1, x2=1, y1=1, y2=0)).encode(
                x=alt.X('Time'), y=alt.Y('Battery (%)', scale=alt.Scale(domain=[0, 100]))).properties(height=250), use_container_width=True)
        with c_right:
            st.markdown("#### 📊 Состояния")
            st.altair_chart(alt.Chart(df).mark_bar().encode(
                x='count()', y=alt.Y('Status', sort='-x'), color='Status').properties(height=250), use_container_width=True)

elif mode == "Сравнительный анализ (Трафик)":
    st.info("ℹ️ Сравнение влияния плотности трафика на энергоэффективность (20 прогонов).")
    if st.button("📊 Запустить анализ трафика"):
        results = []
        progress_bar = st.progress(0)
        for i in range(10):
            df, _ = run_single_simulation('Sunny', 'Low', d_in)
            results.append({'Режим': 'Низкий трафик', 'Потребление (%)': 100 - df['Battery (%)'].iloc[-1]})
            progress_bar.progress((i + 1) / 20)
        for i in range(10):
            df, _ = run_single_simulation('Sunny', 'High (Rush Hour)', d_in)
            results.append({'Режим': 'Час пик', 'Потребление (%)': 100 - df['Battery (%)'].iloc[-1]})
            progress_bar.progress((i + 11) / 20)
        progress_bar.empty()
        
        st.subheader("Результаты: Влияние трафика")
        chart = alt.Chart(pd.DataFrame(results)).mark_boxplot(extent='min-max', size=50).encode(
            x=alt.X('Режим', title=None),
            y=alt.Y('Потребление (%)', scale=alt.Scale(zero=False)),
            color='Режим'
        ).properties(title='Разброс энергопотребления', height=400)
        st.altair_chart(chart, use_container_width=True)

elif mode == "Анализ влияния погоды":
    st.info("ℹ️ Исследование зависимости средней скорости от погодных условий. Фиксируется низкий трафик.")
    
    if st.button("🌧️ Запустить анализ погоды"):
        results_weather = []
        progress_bar = st.progress(0)
        total_runs = 20
        
        for i in range(int(total_runs/2)):
            df, _ = run_single_simulation('Sunny', 'Low', d_in)
            results_weather.append({
                'Погода': 'Ясно (Sunny)', 
                'Ср. скорость (км/ч)': df['Speed (km/h)'].mean()
            })
            progress_bar.progress((i + 1) / total_runs)
            
        for i in range(int(total_runs/2)):
            df, _ = run_single_simulation('Rainy/Foggy', 'Low', d_in)
            results_weather.append({
                'Погода': 'Дождь/Туман', 
                'Ср. скорость (км/ч)': df['Speed (km/h)'].mean()
            })
            progress_bar.progress((i + 1 + int(total_runs/2)) / total_runs)
            
        progress_bar.empty()
        df_w = pd.DataFrame(results_weather)
        
        st.subheader("Результаты: Влияние погоды на скорость")
        
        weather_chart = alt.Chart(df_w).mark_boxplot(extent='min-max', size=60).encode(
            x=alt.X('Погода', title=None),
            y=alt.Y('Ср. скорость (км/ч)', scale=alt.Scale(zero=False), title='Средняя скорость (км/ч)'),
            color=alt.Color('Погода', scale=alt.Scale(scheme='set2')),
            tooltip=['Погода', 'Ср. скорость (км/ч)']
        ).properties(
            title='Зависимость средней скорости от погодных условий',
            height=400
        ).interactive()
        
        st.altair_chart(weather_chart, use_container_width=True)
        
        avg_sunny = df_w[df_w['Погода']=='Ясно (Sunny)']['Ср. скорость (км/ч)'].mean()
        avg_rainy = df_w[df_w['Погода']=='Дождь/Туман']['Ср. скорость (км/ч)'].mean()
        diff = ((avg_sunny - avg_rainy) / avg_sunny) * 100
        
        st.success(f"📉 В условиях дождя и тумана средняя скорость снизилась в среднем на **{diff:.1f}%** по сравнению с ясной погодой.")