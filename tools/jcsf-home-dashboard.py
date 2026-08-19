import sys
import random
import numpy as np
from PyQt6.QtCore import QTimer, Qt
from PyQt6.QtWidgets import (
    QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout,
    QPushButton, QLabel, QFrame, QGridLayout, QProgressBar
)
import pyqtgraph as pg

class JCSFHomeSimulator:
    """Simulador de la física del ciclo y del diagnóstico ciberfísico"""
    def __init__(self):
        # Parámetros nominales
        self.UA_nominal = 350.0  # W/K
        self.oil_baseline = 2.0  # % de concentración inicial
        
        # Estados dinámicos
        self.time = 0.0
        self.oil_concentration = self.oil_baseline
        self.UA_real = self.UA_nominal
        self.superheat = 5.0  # K
        self.mahalanobis_distance = 0.5
        
        # Estado del sistema: 0=Normal, 1=Oil Logging, 2=Barrido (Sweep)
        self.system_state = 0 
        self.sweep_timer = 0.0
        
    def step(self):
        self.time += 1.0
        
        # Estado NORMAL
        if self.system_state == 0:
            # Acumulación lenta de aceite (simulando baja frecuencia del inversor)
            self.oil_concentration += random.uniform(0.1, 0.2)
            
            # El aceite actúa como aislante térmico, reduciendo el coeficiente UA
            degradation_factor = max(0.65, 1.0 - (self.oil_concentration - self.oil_baseline) * 0.015)
            self.UA_real = self.UA_nominal * degradation_factor
            
            # Superheat con ruido térmico normal
            self.superheat = 5.0 + random.uniform(-0.2, 0.2)
            
            # Distancia de Mahalanobis basada en el residuo de UA y fluctuación
            ua_residual = abs(self.UA_nominal - self.UA_real) / self.UA_nominal
            self.mahalanobis_distance = (ua_residual * 15.0) + random.uniform(0.1, 0.3)
            
            # Transición a OIL LOGGING si se supera el umbral crítico de aceite (12%)
            if self.oil_concentration >= 12.0:
                self.system_state = 1
                
        # Estado de OIL LOGGING (Atrapamiento Confirmado)
        elif self.system_state == 1:
            self.oil_concentration += random.uniform(0.05, 0.1) # Sigue acumulando
            degradation_factor = max(0.65, 1.0 - (self.oil_concentration - self.oil_baseline) * 0.015)
            self.UA_real = self.UA_nominal * degradation_factor
            
            # El atrapamiento genera "hunting" (oscilaciones inestables en el sobrecalentamiento)
            # Simulación de la dinámica de balanceo térmico
            hunting = 2.5 * np.sin(self.time * 0.3)
            self.superheat = 5.0 + hunting + random.uniform(-0.3, 0.3)
            
            # La distancia de Mahalanobis se dispara debido al hunting y la caída de UA
            self.mahalanobis_distance = 6.5 + random.uniform(-0.5, 0.5)
            
        # Estado de BARRIDO ACTIVO (Recuperación)
        elif self.system_state == 2:
            self.sweep_timer += 1.0
            
            # El compresor acelera y arrastra el aceite de regreso
            self.oil_concentration = max(self.oil_baseline, self.oil_concentration - 1.5)
            
            # UA se recupera rápidamente
            degradation_factor = max(0.65, 1.0 - (self.oil_concentration - self.oil_baseline) * 0.015)
            self.UA_real = self.UA_nominal * degradation_factor
            
            # Superheat transitorio por rampa de velocidad
            self.superheat = 6.5 + random.uniform(-0.5, 0.5)
            
            # Mahalanobis se reduce progresivamente
            self.mahalanobis_distance = max(0.5, self.mahalanobis_distance - 1.0)
            
            # Fin del ciclo de barrido (10 segundos)
            if self.oil_concentration <= self.oil_baseline:
                self.system_state = 0
                self.sweep_timer = 0.0

    def trigger_sweep(self):
        if self.system_state != 2:
            self.system_state = 2
            self.sweep_timer = 0.0


class JCSFHomeDashboard(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("JCSF-Home | Laboratorio de Diagnóstico Ciberfísico")
        self.resize(1100, 700)
        
        self.simulator = JCSFHomeSimulator()
        
        # Historial para los gráficos
        self.time_history = []
        self.ua_history = []
        self.oil_history = []
        self.sh_history = []
        self.mahalanobis_history = []
        
        self.init_ui()
        
        # Configurar Timer para actualización (1 segundo = 1 paso de simulación)
        self.timer = QTimer()
        self.timer.timeout.connect(self.update_data)
        self.timer.start(1000)

    def init_ui(self):
        # Crear widget principal y layouts
        main_widget = QWidget()
        self.setCentralWidget(main_widget)
        main_layout = QHBoxLayout(main_widget)
        
        # ── PANEL DE CONTROL IZQUIERDO ────────────────────────────────────────
        control_panel = QVBoxLayout()
        control_panel.setContentsMargins(10, 10, 10, 10)
        
        # Título del panel
        title_lbl = QLabel("JCSF-HOME v2.0")
        title_lbl.setStyleSheet("font-size: 18px; font-weight: bold; color: #2c3e50;")
        sub_lbl = QLabel("FIRMWARE INVERTER INTEGRADO")
        sub_lbl.setStyleSheet("font-size: 10px; color: #7f8c8d; font-weight: bold; margin-bottom: 15px;")
        control_panel.addWidget(title_lbl)
        control_panel.addWidget(sub_lbl)
        
        # Estado del Sistema (Visual Card)
        self.state_card = QFrame()
        self.state_card.setFrameShape(QFrame.Shape.Box)
        self.state_card.setStyleSheet("background-color: #2ecc71; border-radius: 6px; padding: 15px; border: none;")
        card_layout = QVBoxLayout(self.state_card)
        self.state_title_lbl = QLabel("ESTADO: NORMAL")
        self.state_title_lbl.setStyleSheet("font-size: 14px; font-weight: bold; color: white;")
        self.state_desc_lbl = QLabel("Eficiencia térmica óptima. Lubricación adecuada.")
        self.state_desc_lbl.setStyleSheet("font-size: 10px; color: #e8f8f5;")
        self.state_desc_lbl.setWordWrap(True)
        card_layout.addWidget(self.state_title_lbl)
        card_layout.addWidget(self.state_desc_lbl)
        control_panel.addWidget(self.state_card)
        
        # Métricas Numéricas en Tiempo Real
        grid_metrics = QGridLayout()
        grid_metrics.setSpacing(10)
        
        # UA
        ua_box = QFrame()
        ua_box.setStyleSheet("background-color: #f8f9fa; border: 1px solid #e2e8f0; border-radius: 4px; padding: 8px;")
        vbox_ua = QVBoxLayout(ua_box)
        vbox_ua.addWidget(QLabel("Coeficiente UA (Estimado)"))
        self.ua_val_lbl = QLabel("350.0 W/K")
        self.ua_val_lbl.setStyleSheet("font-size: 16px; font-weight: bold; color: #2c3e50;")
        vbox_ua.addWidget(self.ua_val_lbl)
        grid_metrics.addWidget(ua_box, 0, 0)
        
        # Oil Concentration
        oil_box = QFrame()
        oil_box.setStyleSheet("background-color: #f8f9fa; border: 1px solid #e2e8f0; border-radius: 4px; padding: 8px;")
        vbox_oil = QVBoxLayout(oil_box)
        vbox_oil.addWidget(QLabel("Concentración de Aceite"))
        self.oil_val_lbl = QLabel("2.0 %")
        self.oil_val_lbl.setStyleSheet("font-size: 16px; font-weight: bold; color: #2980b9;")
        vbox_oil.addWidget(self.oil_val_lbl)
        grid_metrics.addWidget(oil_box, 0, 1)
        
        # Superheat
        sh_box = QFrame()
        sh_box.setStyleSheet("background-color: #f8f9fa; border: 1px solid #e2e8f0; border-radius: 4px; padding: 8px;")
        vbox_sh = QVBoxLayout(sh_box)
        vbox_sh.addWidget(QLabel("Sobrecalentamiento (SH)"))
        self.sh_val_lbl = QLabel("5.0 K")
        self.sh_val_lbl.setStyleSheet("font-size: 16px; font-weight: bold; color: #e67e22;")
        vbox_sh.addWidget(self.sh_val_lbl)
        grid_metrics.addWidget(sh_box, 1, 0)
        
        # Mahalanobis
        dm_box = QFrame()
        dm_box.setStyleSheet("background-color: #f8f9fa; border: 1px solid #e2e8f0; border-radius: 4px; padding: 8px;")
        vbox_dm = QVBoxLayout(dm_box)
        vbox_dm.addWidget(QLabel("Distancia Mahalanobis (Residuo)"))
        self.dm_val_lbl = QLabel("0.50")
        self.dm_val_lbl.setStyleSheet("font-size: 16px; font-weight: bold; color: #8e44ad;")
        vbox_dm.addWidget(self.dm_val_lbl)
        grid_metrics.addWidget(dm_box, 1, 1)
        
        control_panel.addLayout(grid_metrics)
        
        # Barra de progreso del ciclo de barrido
        self.sweep_progress = QProgressBar()
        self.sweep_progress.setRange(0, 100)
        self.sweep_progress.setValue(0)
        self.sweep_progress.setStyleSheet("QProgressBar { border: 1px solid #ccd1d9; border-radius: 4px; text-align: center; } "
                                         "QProgressBar::chunk { background-color: #3498db; }")
        control_panel.addWidget(QLabel("Progreso del Ciclo de Recuperación:"))
        control_panel.addWidget(self.sweep_progress)
        
        # Botones de Acción
        self.btn_sweep = QPushButton("Iniciar Ciclo de Barrido Manual")
        self.btn_sweep.setStyleSheet("background-color: #3498db; color: white; font-weight: bold; padding: 10px; border-radius: 4px; border: none;")
        self.btn_sweep.clicked.connect(self.simulator.trigger_sweep)
        control_panel.addWidget(self.btn_sweep)
        
        self.btn_reset = QPushButton("Reiniciar Simulación")
        self.btn_reset.setStyleSheet("background-color: #95a5a6; color: white; font-weight: bold; padding: 8px; border-radius: 4px; border: none;")
        self.btn_reset.clicked.connect(self.reset_sim)
        control_panel.addWidget(self.btn_reset)
        
        control_panel.addStretch()
        main_layout.addLayout(control_panel, stretch=1)
        
        # ── PANEL DE GRÁFICOS DERECHO ─────────────────────────────────────────
        graphs_panel = QVBoxLayout()
        
        # Configurar gráficos de pyqtgraph para que combinen con la paleta de colores
        pg.setConfigOption('background', '#ffffff')
        pg.setConfigOption('foreground', '#333333')
        
        # Gráfico Superior: Coeficiente Térmico UA y Concentración de Aceite
        self.plot_thermal = pg.PlotWidget(title="Estimación Térmica (Filtro Kalman Dual-EKF)")
        self.plot_thermal.addLegend()
        self.plot_thermal.showGrid(x=True, y=True)
        self.plot_thermal.setLabel('left', 'Coeficiente de Transferencia UA', units='W/K')
        self.plot_thermal.setLabel('bottom', 'Tiempo', units='s')
        
        self.curve_ua = self.plot_thermal.plot(name="UA Real (Estimado)", pen=pg.mkPen(color='#2c3e50', width=2.5))
        self.curve_oil = self.plot_thermal.plot(name="Concentración Aceite (%)", pen=pg.mkPen(color='#3498db', width=2, style=Qt.PenStyle.DashLine))
        
        # Gráfico Inferior: Sobrecalentamiento (Superheat) y Mahalanobis
        self.plot_control = pg.PlotWidget(title="Análisis de Estabilidad y Residuos de Falla")
        self.plot_control.addLegend()
        self.plot_control.showGrid(x=True, y=True)
        self.plot_control.setLabel('left', 'SH (K) / Distancia DM²', units='')
        self.plot_control.setLabel('bottom', 'Tiempo', units='s')
        
        self.curve_sh = self.plot_control.plot(name="Sobrecalentamiento (SH)", pen=pg.mkPen(color='#e67e22', width=2))
        self.curve_dm = self.plot_control.plot(name="Residuo Mahalanobis (DM²)", pen=pg.mkPen(color='#8e44ad', width=2.5))
        
        # Línea de umbral de falla en Mahalanobis (DM^2 = 4.5)
        self.threshold_line = pg.InfiniteLine(pos=4.5, angle=0, pen=pg.mkPen(color='#e74c3c', width=1.5, style=Qt.PenStyle.DashLine), name="Umbral Falla")
        self.plot_control.addItem(self.threshold_line)
        
        graphs_panel.addWidget(self.plot_thermal)
        graphs_panel.addWidget(self.plot_control)
        main_layout.addLayout(graphs_panel, stretch=2.5)

    def update_data(self):
        # Avanzar el paso de simulación
        self.simulator.step()
        
        # Actualizar historial
        self.time_history.append(self.simulator.time)
        self.ua_history.append(self.simulator.UA_real)
        self.oil_history.append(self.simulator.oil_concentration)
        self.sh_history.append(self.simulator.superheat)
        self.mahalanobis_history.append(self.simulator.mahalanobis_distance)
        
        # Mantener historial en una ventana de 60 segundos
        if len(self.time_history) > 60:
            self.time_history.pop(0)
            self.ua_history.pop(0)
            self.oil_history.pop(0)
            self.sh_history.pop(0)
            self.mahalanobis_history.pop(0)
            
        # Actualizar componentes de la UI
        self.ua_val_lbl.setText(f"{self.simulator.UA_real:.1f} W/K")
        self.oil_val_lbl.setText(f"{self.simulator.oil_concentration:.1f} %")
        self.sh_val_lbl.setText(f"{self.simulator.superheat:.1f} K")
        self.dm_val_lbl.setText(f"{self.simulator.mahalanobis_distance:.2f}")
        
        # Gestión del estado visual
        if self.simulator.system_state == 0:
            self.state_card.setStyleSheet("background-color: #2ecc71; border-radius: 6px; padding: 15px; border: none;")
            self.state_title_lbl.setText("ESTADO: NORMAL")
            self.state_desc_lbl.setText("Eficiencia térmica óptima. Ruido filtrado por Shannon.")
            self.sweep_progress.setValue(0)
        elif self.simulator.system_state == 1:
            self.state_card.setStyleSheet("background-color: #e74c3c; border-radius: 6px; padding: 15px; border: none;")
            self.state_title_lbl.setText("ALERTA: TRAPAMIENTO DE ACEITE")
            self.state_desc_lbl.setText("Atrapamiento confirmado por Mahalanobis. Hunting detectado.")
            self.sweep_progress.setValue(0)
        elif self.simulator.system_state == 2:
            self.state_card.setStyleSheet("background-color: #3498db; border-radius: 6px; padding: 15px; border: none;")
            self.state_title_lbl.setText("FIRMWARE: BARRIDO ACTIVO")
            self.state_desc_lbl.setText("Inversor operando a 75 Hz. Arrastrando lubricante al compresor.")
            # El ciclo dura 10 pasadas de simulación
            progress = int((self.simulator.sweep_timer / 10.0) * 100)
            self.sweep_progress.setValue(min(100, progress))
            
        # Actualizar curvas de los gráficos
        self.curve_ua.setData(self.time_history, self.ua_history)
        self.curve_oil.setData(self.time_history, self.oil_history)
        self.curve_sh.setData(self.time_history, self.sh_history)
        self.curve_dm.setData(self.time_history, self.mahalanobis_history)

    def reset_sim(self):
        self.simulator = JCSFHomeSimulator()
        self.time_history.clear()
        self.ua_history.clear()
        self.oil_history.clear()
        self.sh_history.clear()
        self.mahalanobis_history.clear()
        self.update_data()


if __name__ == "__main__":
    app = QApplication(sys.argv)
    window = JCSFHomeDashboard()
    window.show()
    sys.exit(app.exec())
