
import os
os.environ.setdefault("FOR_DISABLE_CONSOLE_CTRL_HANDLER", "1")
scriptDir = os.getcwd()
import sys
sys.path.append(os.path.join(scriptDir,"plm python functions" ))
sys.path.append(os.path.join(scriptDir,"basler python functions" ))
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
import pandas as pd
import shutil
from scipy.ndimage import label, center_of_mass  
plt.close('all')
from PyQt5.QtWidgets import (
    QApplication, QWidget, QVBoxLayout, QHBoxLayout, QGridLayout, QFormLayout, QPushButton, QLineEdit, QLabel, QFileDialog
)

from PyQt5.QtCore import QTimer, QSettings
from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg as FigureCanvas
import matplotlib
matplotlib.use('Agg')

from generatePhaseTilt import generate_phase_tilt
from HGMode import HG_mode
from ampModPhase import amp_mod_phase
from superPixelSet import super_pixel_set
from superPixelSet_numba import super_pixel_set_numba
from superPixelSetInit import super_pixel_set_init

from superPixelFrames import super_pixel_frames
from saveSuperPixelImages import save_super_pixel_images
from wavefrontCorrection import wavefront_correction
from phaseScanningFrameGenerator import phase_scanning_frame_generator
from ampRampFrameGenerator import amp_ramp_frame_generator
from ampRampFrameGenerator_v2 import amp_ramp_frame_generator_v2
from findGlobalPhaseMinimum2 import find_global_phase_minimum_2
from grab50Images import grab_50_images
from tiltMapping import tilt_mapping
from overlapOptimiser import overlap_optimiser
from slider import slider
from moveSliderToNotAttenuator import move_slider_to_not_attenuator

from cameraUtils import enable_hardware_trigger
from loadLastPhaseCorrections import load_last_phase_corrections
from savePhaseFile import save_phase_file

from applyDarkTheme import apply_dark_theme
from applyDarkPlotTheme import apply_dark_plot_theme

from polMeasure import pol_measure, stokes_measure, park_on_channel
from loadMultibeamData import load_multibeam_data
from multiBeamSequence import multi_beam_seq
from polAnalyse49Beams import pol_analyse_49_beams
from beamAPhaseOptimiser49Beams import beam_A_phase_optimiser_49_beams
from multispotPolAnalysis import multispot_pol_analysis
from loadPoincare import load_poincare
from simulateCameraImage import simulate_camera_image
from plough_pol_analyser import plough_pol
from bigSpotPolAnalyser import big_spot_pol_analyser
from hardwareTriggerROIOffset import hardware_trigger_roi_offset
from singleSpotPolAnalysis import single_spot_pol_analysis
from qwpCalibration import qwp_calibration
from laserMonitor import validate_with_camera
from linearTarget import linear_optimiser, delay_meter
from overlapOptimiser_v2 import OverlapConfig
from referenceSpots import (reference_field, load_cfg as load_ref_cfg, save_cfg as save_ref_cfg,
                            align_references, calibrate_phase, phase_monitor)
from ploughBurst import (calibrate_plough, plough_burst, refine_calibration,
                         calibrate_analyser_from_burst, reanalyse_burst)

import ctypes
from PLMController import PLMController 
import time

import nidaqmx
from nidaqmx.constants import TerminalConfiguration
from collections import deque

#----------------------------------Basler camera config
from pypylon import pylon
from pypylon import genicam
import cv2
import matplotlib.patches as patches
import collections
from camera_config import camConfig
from basler_centroid import baslerCentroid

#------------ ----------------------Open the camera
tl_factory = pylon.TlFactory.GetInstance()
devices = tl_factory.EnumerateDevices()

if len(devices) == 0:
    print("No camera found!")
    exit(1)

camera = pylon.InstantCamera(tl_factory.CreateFirstDevice())
camera.Open()
print("Found Basler ", camera.GetDeviceInfo().GetModelName(), 'camera')
camera.ChunkModeActive.SetValue(True)

camera.ChunkSelector.SetValue("Timestamp")
camera.ChunkEnable.SetValue(True)

camera.ChunkSelector.SetValue("Framecounter")
camera.ChunkEnable.SetValue(True)
#----------------------------------Config ROI parameters
exposureTime = 2000
timing_data=[]
#-------------------------------------------------------
# camConfig(camera, image_height, image_width, int(offset_x-image_width/2),int(offset_y - image_height/2), exposureTime)
camConfig(camera, 512, 512, 0, 0, exposureTime)
img = np.zeros((512 , 512))
camera.StartGrabbing(pylon.GrabStrategy_LatestImageOnly)


cols, rows = 1358 , 800

default_grating_periods = np.array([10,12,30,12])

plm_hologram = []
superPixelFrames = []
imgs = []

boxNames = ['Beam A x grating period', 'Beam A y grating period', 'Beam B x grating period', 'Beam B y grating period' ]
buttonNames = ['Beam A x tilt off', 'Beam A y tilt off', 'Beam B x tilt off', 'Beam B y tilt off' ]
HGboxNames = ['Beam A HG mode (n, m)', 'Beam B HG mode (n,m)']
beamWaistboxNames = ['Beam A waist (x, y)', 'Beam B waist (x,y)']
beamCentreboxNames = ['Beam A centre (x, y)', 'Beam B centre (x,y)']

MAX_FRAMES = 70
N = 1358
M = 800

# fullpath = r'D:\PLM\plm python control\wrappers\Display port\bin\plmctrl.dll'
numHolograms = 24

relativePath = r'..\bin\plmctrl.dll'

# # Create PLMController instance
plm = PLMController(MAX_FRAMES, N, M, relativePath, 1920, 0)

plm.open()

# phase_levels = np.array([0.004, 0.017, 0.036, 0.058, 0.085, 0.117, 0.157, 0.217, 0.296, 0.4, 0.5, 0.605, 0.713, 0.82, 0.922, 0.981, 1], dtype=np.float32)
# plm.set_lookup_table(np.asfortranarray(phase_levels))

# # set phase map
phase_map = np.array([
    [0, 0, 0, 0],
    [1, 0, 0, 0],
    [0, 1, 0, 0],
    [1, 1, 0, 0],
    [0, 0, 1, 0],
    [1, 0, 1, 0],
    [0, 1, 1, 0],
    [1, 1, 1, 0],
    [0, 0, 0, 1],
    [1, 0, 0, 1],
    [0, 1, 0, 1],
    [1, 1, 0, 1],
    [0, 0, 1, 1],
    [1, 0, 1, 1],
    [0, 1, 1, 1],
    [1, 1, 1, 1],
])

phase_map_order = (14, 1, 10, 6, 2, 15, 11, 7, 3, 16, 12, 8, 4, 13, 9, 5)
phase_map_order = tuple(x - 1 for x in phase_map_order)
phase_map = phase_map[phase_map_order,:]
plm.set_phase_map(phase_map)
# time.sleep(2)   
plm.start_ui()

import json
CONFIG_FILE = "beam_config.json"
class InteractiveGUI(QWidget):
    def __init__(self):
        super().__init__()

        # Force digital trigger line LOW at startup
        try:
            init_task = nidaqmx.Task()
            init_task.do_channels.add_do_chan("Dev1/port0/line0")
            init_task.write(False)   # Set line LOW
            init_task.stop()
            init_task.close()
        except Exception as e:
            print("Warning: Failed to initialize trigger line low:", e)

        self.settings = QSettings("plm_GUI")
        #****************************************************

        # ---- Photodiode laser monitor (Dev1/ai0 via BNC-2110, switch on GS) ----
        self.daq_history_seconds = 30
        self.daq_poll_ms = 100
        self.daq_history_len = int(self.daq_history_seconds * 1000 / self.daq_poll_ms)
        self.daq_times = deque(maxlen=self.daq_history_len)
        self.daq_volts = deque(maxlen=self.daq_history_len)
        self.daq_t0 = time.time()
        self.daq_task = None
        try:
            from laserMonitor import LaserMonitor
            self.laser_monitor = LaserMonitor(channel="Dev1/ai0").start()
            self.daq_timer = QTimer(self)
            self.daq_timer.timeout.connect(self.update_daq_reading)
            self.daq_timer.start(self.daq_poll_ms)
        except Exception as e:
            print(f"Warning: photodiode monitor not started: {e}")
            self.laser_monitor = None

        self.init_ui()

        self.timer = QTimer(self)
        self.timer.timeout.connect(self.update_camera_feed)
        self.timer.start(100)  # Update every 100ms
        self.camera = camera


#****************************************************
        self.ELLser = None
        self.serial_port = 'COM4'  
        self.baudrate = 9600
        self.slider_serial_no = "10600312"

        self.ref_cfg = load_ref_cfg()  

        # Load saved corrections
        load_last_phase_corrections(
            CONFIG_FILE,
            self._import_loaded_phase
        )

    def _load_phase_file(self, path):
        if path.endswith(".npy"):
            return np.load(path)
        elif path.endswith(".csv"):
            return np.loadtxt(path, delimiter=",")
        else:
            return np.loadtxt(path)

    def _import_loaded_phase(self, beam_name, path):
        data = self._load_phase_file(path)

        if beam_name == "A":
            self.beam_A_correction_data = data
        elif beam_name == "B":
            self.beam_B_correction_data = data

    def switch_to_free_streaming(self):
        """Return camera + PLM to free-running live streaming mode."""
        print('\nSwitching back to free streaming')
        self.camera.TriggerMode.SetValue("Off")
        self.camera.OffsetX.SetValue(0)
        self.camera.OffsetY.SetValue(0)
        self.camera.Width.SetValue(512)
        self.camera.Height.SetValue(512)
        self.camera.StartGrabbing(pylon.GrabStrategy_LatestImageOnly)
        plm.set_frame(0)
        time.sleep(0.5)
        plm.play()
        plm.play()

    def init_ui(self):
        # apply_dark_theme(self)
        self.camera = camera
        self.zoom_enabled = False  # Tracks zoom state for phase map before it is sent to plm
        self.bitpack_enabled = False # Don't bitpack until ready
        self.img_zoom_enabled = False  # Flag to track whether zoom is active or not
        self.grab_centroid_enabled = False #Only get centroid when button is pressed
        self.hardware_triggering_enabled = False # Default Camera triggering mode is free streaming 
        self.centroid_x = None  # Store x-coordinate of centroid
        self.centroid_y = None  # Store y-coordinate of centroid
        self.zoom_counter = 0 
        self.beam_A_SP_scan_enabled= False
        self.beam_B_SP_scan_enabled= False

        self.countOfImagesToGrab = None
        self.image_height = None
        self.image_width = None
        self.offset_x = None
        self.offset_y = None

        self.clear_beam_A_correction_flag = False
        self.clear_beam_B_correction_flag = False

        self.beam_A_complex_field_measurement_enabled = False 
        self.beam_B_complex_field_measurement_enabled = False

        self.phase_scan_frame_flag = False
        self.polarisation_measurement_flag = False
        self.amp_ramp_frame_flag = False
        self.grab_50_flag = False
        self.task = nidaqmx.Task()
        self.task.do_channels.add_do_chan("Dev1/port0/line0")    
        
        self.xdata = collections.deque(maxlen=200)  
        self.ydata = collections.deque(maxlen=200)

        self.multibeam_flag = False
        self.tilt_mapping_flag = False
        self.overlap_optimiser_flag = False
        self.multibeam_seq_flag = False
        self.slider_flag = False
        self.slider_position = None
        self.multibeam_overlap_optimiser_flag = False
        self.multibeam_flatness_optimiser_flag = False
        self.pol_analyse_49_beams_flag = False
        self.multispot_pol_analysis_flag = False
        self.beam_A_phase_optimiser_49_beams_flag = False
        self.multibeam_file_path = None
        self.poincare_file_path = None
        self.poincare_beam_flag = False
        self.plough_pol_flag = False
        self.big_spot_pol_flag = False
        self.qwp_cal_flag = False
        self.stokes_flag = False
        self.plough_burst_flag = False

        
        """Set up the GUI layout and widgets."""
        self.main_layout = QHBoxLayout()
        
        # ======= LEFT COLUMN: Buttons & Inputs =======
        self.control_layout = QVBoxLayout()
        self.control_layout.setSpacing(2)  # Reduce spacing between widgets
        self.control_layout.setContentsMargins(5, 5, 5, 5)  # Reduce margins

        # ======= MIDDLE COLUMN (new buttons) =======
        self.middle_layout = QVBoxLayout()
        self.middle_layout.setSpacing(2)  # Reduce spacing between widgets
        self.middle_layout.setContentsMargins(5, 5, 5, 5)  # Reduce margins

        form_layout = QFormLayout()
        form_layout.setSpacing(2)
        
        self.setGeometry(200, 100, 1200, 800)  

        self.labels = []
        self.inputs = []
        self.buttons = []

        self.user_values = [0] * 20 
        self.button_states = [False] * 4  
        
        self.beam_A_correction_data = np.zeros((rows, cols))  # Store beam A correction here
        self.beam_B_correction_data = np.zeros((rows, cols))  # Store beam B correction here

        for i in range(4):
            label = QLabel(boxNames[i])
            input_box = QLineEdit(self)
            input_box.setText(str(default_grating_periods[i]))  
            input_box.setMaximumWidth(50)
            form_layout.addRow(label, input_box)
            self.inputs.append(input_box)

        self.control_layout.addLayout(form_layout)  # Add input fields to left column           

        # Tilt ON/OFF buttons        
        for i in range(4):
            button = QPushButton(buttonNames[i])
            button.setCheckable(True)  # Makes the button toggleable
            button.clicked.connect(lambda _, idx=i: self.toggle_button(idx))
            self.control_layout.addWidget(button)
            self.buttons.append(button)

       
        # Load Beam A phase correction pattern button
        self.beamA_correction_button = QPushButton('Load Beam A phase correction', self)
        self.beamA_correction_button.clicked.connect(self.beam_A_correction)
        self.control_layout.addWidget(self.beamA_correction_button)   
       
        # Load Beam B phase correction pattern button
        self.beamB_correction_button = QPushButton('Load Beam B phase correction', self)
        self.beamB_correction_button.clicked.connect(self.beam_B_correction)
        self.control_layout.addWidget(self.beamB_correction_button)
        
        # HG mode selection input boxes
        form_layout2 = QFormLayout()
        for i in range(2):
            label = QLabel(HGboxNames[i])
            hbox = QHBoxLayout()
            
            input_box1 = QLineEdit(self)
            input_box1.setText("0")
            input_box1.setMaximumWidth(30)

            input_box2 = QLineEdit(self)
            input_box2.setText("0")
            input_box2.setMaximumWidth(30)

            hbox.addWidget(input_box1)
            hbox.addWidget(input_box2)
            self.inputs.append(input_box1)
            self.inputs.append(input_box2)
            
            form_layout2.addRow(label, hbox)

        self.control_layout.addLayout(form_layout2)           
        
        # Beam waist input boxes
        form_layout3 = QFormLayout()
        for i in range(2):
            label = QLabel(beamWaistboxNames[i])

            hbox = QHBoxLayout()
            input_box1 = QLineEdit(self)
            input_box1.setText("900")
            input_box1.setMaximumWidth(50)
            
            input_box2 = QLineEdit(self)
            input_box2.setText("900")
            input_box2.setMaximumWidth(50)
            
            hbox.addWidget(input_box1)
            hbox.addWidget(input_box2)
            self.inputs.append(input_box1)
            self.inputs.append(input_box2)
        
            form_layout3.addRow(label, hbox)

        self.control_layout.addLayout(form_layout3)
        
        # Beam centre input boxes
        form_layout4 = QFormLayout()
        for i in range(2):
            label = QLabel(beamCentreboxNames[i])

            hbox = QHBoxLayout()
            input_box1 = QLineEdit(self)
            input_box1.setText("0")
            input_box1.setMaximumWidth(50)
            
            input_box2 = QLineEdit(self)
            input_box2.setText("0")
            input_box2.setMaximumWidth(50)
            
            hbox.addWidget(input_box1)
            hbox.addWidget(input_box2)
            self.inputs.append(input_box1)
            self.inputs.append(input_box2)
        
            form_layout3.addRow(label, hbox)

        self.control_layout.addLayout(form_layout4)
        
        # Amplitude and phase input boxes
        form_layout5 = QFormLayout()
        beam_settings = [
            ("Beam A Amplitude", "1"),
            ("Beam B Amplitude", "1"),
            ("Beam A global phase (%)", "50"),
            ("Beam B global phase (%)", "0"),
        ]

        for label_text, default_val in beam_settings:
            label = QLabel(label_text)
            input_box = QLineEdit(self)
            input_box.setText(default_val)
            input_box.setMaximumWidth(50)
            self.inputs.append(input_box)
            # self.inputs.append(input_box2)
            form_layout5.addRow(label, input_box)

        self.control_layout.addLayout(form_layout5)
                                
        # Bitpack button
        self.bitpack_button = QPushButton('Bitpack frames', self)
        self.bitpack_button.setStyleSheet("""
            QPushButton {
                background-color: #800080;  /* Purple */
                color: white;
                font-weight: bold;
                border-radius: 6px;
                padding: 6px 12px;
            }
            QPushButton:hover {
                background-color: #9932CC;  /* Lighter purple on hover */
            }
        """)
        self.bitpack_button.clicked.connect(self.bitpack_frames)
        self.control_layout.addWidget(self.bitpack_button)
        
        # Update button
        self.button = QPushButton('Update', self)
        self.button.clicked.connect(self.update_value)
        self.control_layout.addWidget(self.button)
        
        # Zoom phase map toggle button
        self.zoom_button = QPushButton('Phase map Zoom', self)
        self.zoom_button.setCheckable(True)
        self.zoom_button.clicked.connect(self.toggle_zoom)
        self.control_layout.addWidget(self.zoom_button)
        
        # Find centroid of image button 
        self.centroid_button = QPushButton('Grab Centroid', self)
        self.centroid_button.clicked.connect(self.toggle_centroid)
        self.centroid_button.clicked.connect(self.centroid_button.setDisabled)
        self.control_layout.addWidget(self.centroid_button)
        
        # Zoom live image toggle button
        self.img_zoom_button = QPushButton('Image Zoom', self)
        self.img_zoom_button.setCheckable(True)
        self.img_zoom_button.clicked.connect(self.img_toggle_zoom)
        self.control_layout.addWidget(self.img_zoom_button)
            
        # Toggle camera Trigger mode
        self.camera_trigger_mode_button = QPushButton('Enable Hardware trigger', self)
        self.camera_trigger_mode_button.setCheckable(True)
        self.camera_trigger_mode_button.clicked.connect(self.camera_trigger_mode)
        self.control_layout.addWidget(self.camera_trigger_mode_button)

        # Beam A super pixel scan button
        self.beam_A_super_pixel_scan_button = QPushButton('Beam A super pixel scan', self)        
        self.beam_A_super_pixel_scan_button.clicked.connect(self.beam_A_SP_scan)
        self.control_layout.addWidget(self.beam_A_super_pixel_scan_button)

        # Beam B super pixel scan button
        self.beam_B_super_pixel_scan_button = QPushButton('Beam B super pixel scan', self)        
        self.beam_B_super_pixel_scan_button.clicked.connect(self.beam_B_SP_scan)
        self.control_layout.addWidget(self.beam_B_super_pixel_scan_button)

        self.control_layout.addStretch()

        # ===========MIDDLE COLUMN ==========

         # Generate plm frame (24 phase maps) that scan global phase and record images using HW triggering button
        self.global_phase_scan_button = QPushButton('Global phase scan frame', self)
        self.global_phase_scan_button.setStyleSheet(
            "background-color: #1ABC9C; color: white; font-weight: bold;")
        self.global_phase_scan_button.clicked.connect(self.global_phase_scan)
        self.middle_layout.addWidget(self.global_phase_scan_button)

        # Ramp the amplitudes and flip the phase by pi halfway through - gives rotating lobes when using HG10+HG01 beams and linear polariser
        self.amp_ramp_button = QPushButton('Amplitude ramp frame' , self)
        self.amp_ramp_button.clicked.connect(self.amplitude_ramp_scan)
        self.middle_layout.addWidget(self.amp_ramp_button)

         # Clear Beam A phase correction pattern button
        self.clear_beamA_correction_button = QPushButton('Clear Beam A phase correction', self)
        self.clear_beamA_correction_button.clicked.connect(self.clear_beam_A_correction)
        self.middle_layout.addWidget(self.clear_beamA_correction_button)   

        # Clear Beam B phase correction pattern button
        self.clear_beamB_correction_button = QPushButton('Clear Beam B phase correction', self)
        self.clear_beamB_correction_button.clicked.connect(self.clear_beam_B_correction)
        self.middle_layout.addWidget(self.clear_beamB_correction_button)  

        # Beam A complex field measurement
        self.beamA_complex_field_button = QPushButton('Beam A complex field measurement', self)
        self.beamA_complex_field_button.clicked.connect(self.beam_A_complex_measurement)
        self.middle_layout.addWidget(self.beamA_complex_field_button)  

        # Beam B complex field measurement
        self.beamB_complex_field_button = QPushButton('Beam B complex field measurement', self)
        self.beamB_complex_field_button.clicked.connect(self.beam_B_complex_measurement)
        self.middle_layout.addWidget(self.beamB_complex_field_button) 

        # Polarisation measurement button
        self.polarisation_measurement_button = QPushButton('Polarisation measurement', self)
        self.polarisation_measurement_button.clicked.connect(self.polarisation_measurement)
        self.middle_layout.addWidget(self.polarisation_measurement_button)   

        self.qwp_cal_button = QPushButton('QWP calibration', self)
        self.qwp_cal_button.clicked.connect(self.qwp_cal)
        self.middle_layout.addWidget(self.qwp_cal_button)

        self.stokes_button = QPushButton('Stokes measurement', self)
        self.stokes_button.clicked.connect(self.stokes_meas)
        self.middle_layout.addWidget(self.stokes_button)

        self.plough_burst_button = QPushButton('Plough burst', self)
        self.plough_burst_button.setStyleSheet("background-color: #2E86C1; color: white; font-weight: bold;")
        self.plough_burst_button.clicked.connect(self.plough_burst_ui)
        self.middle_layout.addWidget(self.plough_burst_button)
        



        # Grab 50 images button
        self.grab_50_button = QPushButton('Grab 50 images', self)
        self.grab_50_button.clicked.connect(self.grab_50)
        self.middle_layout.addWidget(self.grab_50_button)  

        # Load multibeam data button
        self.multibeam_button = QPushButton('Load multibeam parameters', self)
        self.multibeam_button.setStyleSheet("background-color: green; color: white;")
        self.multibeam_button.clicked.connect(self.multibeam)
        self.middle_layout.addWidget(self.multibeam_button)  

        # Run multibeam sequence button
        self.multibeam_seq_button = QPushButton('Run multibeam sequence', self)
        self.multibeam_seq_button.setStyleSheet("background-color: orange; color: white;")
        self.multibeam_seq_button.clicked.connect(self.multibeam_seq)
        self.middle_layout.addWidget(self.multibeam_seq_button) 

        # Run tilt mapping sequence
        self.tilt_map_button = QPushButton('Run tilt map sequence', self)
        self.tilt_map_button.setStyleSheet("background-color: blue; color: white;")
        self.tilt_map_button.clicked.connect(self.tilt_map)
        self.middle_layout.addWidget(self.tilt_map_button) 

        # Run overlap optimiser
        self.overlap_button = QPushButton('Overlap Optimiser', self)
        self.overlap_button.setStyleSheet("background-color: yellow; color: red;")
        self.overlap_button.clicked.connect(self.overlap)
        self.middle_layout.addWidget(self.overlap_button)

        # Run multibeam overlap optimiser
        self.multibeam_overlap_button = QPushButton('Multibeam Overlap Optimiser', self)
        self.multibeam_overlap_button.setStyleSheet("background-color: blue; color: orange;")
        self.multibeam_overlap_button.clicked.connect(self.multibeam_overlap)
        self.middle_layout.addWidget(self.multibeam_overlap_button)

        # Run multibeam flatness optimiser
        self.multibeam_flatness_button = QPushButton('Multibeam Flatness Optimiser', self)
        self.multibeam_flatness_button.setStyleSheet("background-color: magenta; color: white;")
        self.multibeam_flatness_button.clicked.connect(self.multibeam_flatness)
        self.middle_layout.addWidget(self.multibeam_flatness_button)

        # Analyse polarisation of 49 beams
        self.pol_analyse_49_beams_button = QPushButton('Analyse polarisation 49 beams', self)
        self.pol_analyse_49_beams_button.setStyleSheet("background-color: brown; color: white;")
        self.pol_analyse_49_beams_button.clicked.connect(self.polarisation_analyse_49_beams)
        self.middle_layout.addWidget(self.pol_analyse_49_beams_button)

        # Phase shifting Beam A to make all beams linearly polarised
        self.Beam_A_phase_shifting_49_beams_button = QPushButton('Beam A phase optimiser 49 beams', self)
        self.Beam_A_phase_shifting_49_beams_button.setStyleSheet("background-color: pink; color: green;")
        self.Beam_A_phase_shifting_49_beams_button.clicked.connect(self.BA_phase_shifting_49_beams)
        self.middle_layout.addWidget(self.Beam_A_phase_shifting_49_beams_button)

        # Analyse polarisation of any number of spots
        self.multispot_pol_analysis_button = QPushButton('Analysing polarisation of n spots', self)
        self.multispot_pol_analysis_button.setStyleSheet("background-color: cyan; color: black;")
        self.multispot_pol_analysis_button.clicked.connect(self.multispot_polarisation_analysis)
        self.middle_layout.addWidget(self.multispot_pol_analysis_button)

        # Poincare beam button 
        self.poincare_beam_button = QPushButton('Poincare Beam', self)
        self.poincare_beam_button.setStyleSheet("background-color: Yellow; color: magenta;")
        self.poincare_beam_button.clicked.connect(self.poincare_beam)
        self.middle_layout.addWidget(self.poincare_beam_button)

        # Analyse polarisation of plough spot pattern 
        self.plough_pol_button = QPushButton('Plough pol analysis', self)
        self.plough_pol_button.setStyleSheet("background-color: green; color: yellow;")
        self.plough_pol_button.clicked.connect(self.plough_pol_analyser)
        self.middle_layout.addWidget(self.plough_pol_button)

        # Analyse polarisation of big spot pattern 
        self.big_spot_pol_button = QPushButton('Big spot pol analysis', self)
        self.big_spot_pol_button.setStyleSheet("background-color: Blue; color: white;")
        self.big_spot_pol_button.clicked.connect(self.big_spot_pol)
        self.middle_layout.addWidget(self.big_spot_pol_button)
        
        self.middle_layout.addStretch()

        # Slider button 
        self.slider_button = QPushButton('Slider toggle', self)
        self.slider_button.setStyleSheet("background-color: gray; color: yellow;")
        self.slider_button.clicked.connect(self.slider_UI)
        self.middle_layout.addWidget(self.slider_button)

        label = QLabel("Camera acquisition time")
        input_box = QLineEdit(self)
        input_box.setText("0.0")
        input_box.setMaximumWidth(50)
        input_box.textChanged.connect(self.update_camera_acquisition_time)

        self.inputs.append(input_box)
        hbox = QHBoxLayout()
        hbox.addWidget(label)
        hbox.addWidget(input_box)
        self.middle_layout.addLayout(hbox)

        self.saveButton = QPushButton("Save and Close")
        self.saveButton.setStyleSheet("background-color: red; color: white;")
        self.saveButton.clicked.connect(self.save_and_close)
        self.middle_layout.addWidget(self.saveButton)

        self.load_settings()
        # ======= RIGHT COLUMN: Figure Windows =======
        self.figure_layout = QGridLayout()
        
        # Figure 1 (Phase Map)
        self.figure1, self.ax1 = plt.subplots(figsize=(6, 4))
        self.canvas1 = FigureCanvas(self.figure1)
        self.figure_layout.addWidget(self.canvas1, 0, 0)  # Top-right
        
        # Figure 2 (Basler Image & Line Plot)
        self.figure2 = plt.figure(figsize=(6, 5))

        self.gs = self.figure2.add_gridspec(1, 2, width_ratios=[2, 1])  # Default: ax2 takes 2/3, ax3 takes 1/3

        self.ax2 = self.figure2.add_subplot(self.gs[0])  # ax2 on the left
        self.ax3 = self.figure2.add_subplot(self.gs[1])  # ax3 on the right
        self.canvas2 = FigureCanvas(self.figure2)
        self.figure_layout.addWidget(self.canvas2, 1, 0)  # Below first figure
        self.line, = self.ax3.plot([], [], 'b-')

        # ======= DAQ panel (Dev1/ai1) =======
        self.daq_panel = QWidget()
        daq_layout = QVBoxLayout(self.daq_panel)
        self.daq_label = QLabel("PMT output (V)")
        font = self.daq_label.font()
        font.setPointSize(14)
        font.setBold(True)
        self.daq_label.setFont(font)
        daq_layout.addWidget(self.daq_label)

        self.daq_figure, self.daq_ax = plt.subplots(figsize=(6, 2))
        self.daq_canvas = FigureCanvas(self.daq_figure)
        self.daq_line, = self.daq_ax.plot([], [], '-')
        self.daq_ax.set_xlabel("Time (s)")
        self.daq_ax.set_ylabel("AI1 (V)")
        self.daq_ax.set_xlim(-self.daq_history_seconds, 0)
        self.daq_ax.set_ylim(0, 10)
        self.daq_figure.tight_layout()
        daq_layout.addWidget(self.daq_canvas)

        self.figure_layout.addWidget(self.daq_panel, 2, 0)
        
        # ======= Add Layouts to Main Layout =======
        self.main_layout.addLayout(self.control_layout, 1)  # Buttons take 1 part width
        self.main_layout.addLayout(self.middle_layout, 1)
        self.main_layout.addLayout(self.figure_layout, 6)   # Figures take 4 parts width

        # Set layout and window title
        self.setLayout(self.main_layout)
        self.setWindowTitle('PLM GUI')
        apply_dark_theme(self)
        apply_dark_plot_theme(self)

        QTimer.singleShot(0, self.update_value)

    def load_settings(self):
        for i, widget in enumerate(self.inputs):
            if isinstance(widget, QLineEdit):
                value = self.settings.value(f"input_{i}", "")
                widget.setText(value)
        

    def save_and_close(self):
        for i, widget in enumerate(self.inputs):
            if isinstance(widget, QLineEdit):
                self.settings.setValue(f"input_{i}", widget.text())
        self.close()

    def toggle_button(self, idx):
        """Toggles the button state between True and False."""
        self.button_states[idx] = not self.button_states[idx]        
        
    def toggle_zoom(self):
        """Toggles zoom mode and updates the plot."""
        self.zoom_enabled = not self.zoom_enabled
        self.update_value()
               
    def img_toggle_zoom(self):
        # """Toggles zoom mode and updates the plot."""
        self.img_zoom_enabled = not self.img_zoom_enabled
        # self.update_value()

    def camera_trigger_mode(self):
        # """Toggles between hardware triggering and free streaming the camera."""
        self.hardware_triggering_enabled = not self.hardware_triggering_enabled
        self.update_value()
        
    def bitpack_frames(self):
        self.bitpack_enabled = True
        self.update_value()
         
    def toggle_centroid(self):
        """Enables one-shot centroid grabbing."""
        self.grab_centroid_enabled = True

        
    def beam_A_SP_scan(self):
        try:
            park_on_channel("A")
        except Exception as e:
            print(f"Could not set analyser for Beam A: {e}")
        self.beam_A_SP_scan_enabled = True
        self.update_value()

    def beam_B_SP_scan(self):
        try:
            park_on_channel("B")
        except Exception as e:
            print(f"Could not set analyser for Beam B: {e}")
        self.beam_B_SP_scan_enabled = True
        self.update_value()

    def beam_A_complex_measurement(self):
        self.beam_A_complex_field_measurement_enabled = True
        self.update_value()

    def beam_B_complex_measurement(self):
        self.beam_B_complex_field_measurement_enabled = True
        self.update_value()

    def clear_beam_A_correction(self):
        self.clear_beam_A_correction_flag = True
        self.update_value()

    def clear_beam_B_correction(self):
        self.clear_beam_B_correction_flag = True
        self.update_value()

    def global_phase_scan(self):
        self.phase_scan_frame_flag = True
        self.update_value()

    def amplitude_ramp_scan(self):
        self.amp_ramp_frame_flag = True
        self.update_value()

    def polarisation_measurement(self):
        self.polarisation_measurement_flag = True
        self.update_value()

    def grab_50(self):
        self.grab_50_flag = True
        self.update_value()

    def multibeam(self):
        self.multibeam_flag = True
        self.update_value()

    def multibeam_seq(self):
        self.multibeam_seq_flag = True
        self.update_value()

    def tilt_map(self):
        self.tilt_mapping_flag = True
        self.update_value()

    def overlap(self):
        self.overlap_optimiser_flag = True
        self.update_value()

    def multibeam_overlap(self):
        self.multibeam_overlap_optimiser_flag = True
        self.update_value()

    def multibeam_flatness(self):
        self.multibeam_flatness_optimiser_flag = True
        self.update_value()

    def polarisation_analyse_49_beams(self):
        self.pol_analyse_49_beams_flag = True
        self.update_value()

    def multispot_polarisation_analysis(self):
        self.multispot_pol_analysis_flag = True
        self.update_value()

    def BA_phase_shifting_49_beams(self):
        self.beam_A_phase_optimiser_49_beams_flag = True
        self.update_value()

    def poincare_beam(self):
        self.poincare_beam_flag = True
        self.update_value()

    def plough_pol_analyser(self):
        self.plough_pol_flag = True
        self.update_value()

    def big_spot_pol(self):
        self.big_spot_pol_flag = True
        self.update_value()

    def qwp_cal(self):
        self.qwp_cal_flag = True
        self.update_value()

    def stokes_meas(self):
        self.stokes_flag = True
        self.update_value()

    def plough_burst_ui(self):
        self.plough_burst_flag = True
        self.update_value()

    def slider_UI(self):
        if self.slider_flag:   # safeguard
            return
        self.slider_flag = True
        QTimer.singleShot(0, self.update_value)  # avoid recursion

    def update_slider_button_style(self):
        if self.slider_position == "Attenuator":
            self.slider_button.setStyleSheet("background-color: purple; color: yellow;")
        else:
            self.slider_button.setStyleSheet("background-color: green; color: white;")

    def update_camera_acquisition_time(self):
        try:
            value = float(self.inputs[20].text())
            if value < 100:
                value = 100
            print(f"Updated camera acquisition time: {value}")
            self.camera.ExposureTimeAbs.SetValue(value)
            
        except ValueError:
            print("Invalid input — not a float")

    from PyQt5.QtGui import QPixmap

    def save_gui_screenshot(widget, filename):
        pixmap = widget.grab()
        pixmap.save(filename)

    def save_phase_file(beam_key, path):
    # Load existing config (if any)
        cfg = {}
        if os.path.exists(CONFIG_FILE):
            try:
                with open(CONFIG_FILE, "r") as f:
                    cfg = json.load(f)
            except:
                pass
        cfg[beam_key] = path  # e.g. "beam_A_phase_file"

        # Save back to disk
        with open(CONFIG_FILE, "w") as f:
            json.dump(cfg, f)

     
    def beam_A_correction(self):
        """Open a file dialog for the user to load a file."""
        options = QFileDialog.Options()
        file_path, _ = QFileDialog.getOpenFileName(self, "Open File", "", "All Files (*);;Text Files (*.txt);;CSV Files (*.csv);;Numpy Files (*.npy)", options=options)
    
        if file_path:
            loaded_data = None
            # Check if the file is a .npy file (NumPy array)
            if file_path.endswith(".npy"):
                loaded_data = np.load(file_path)
            elif file_path.endswith(".csv"):
                loaded_data = np.loadtxt(file_path, delimiter=",")
            elif file_path.endswith(".txt"):
                loaded_data = np.loadtxt(file_path)
            else:
                print("Unsupported file format")
                return
        
        self.beam_A_correction_data = loaded_data
        save_phase_file("beam_A_phase_file", file_path)

    
    def beam_B_correction(self):
        """Open a file dialog for the user to load a file."""
        options = QFileDialog.Options()
        file_path, _ = QFileDialog.getOpenFileName(self, "Open File", "", "All Files (*);;Text Files (*.txt);;CSV Files (*.csv);;Numpy Files (*.npy)", options=options)
    
        if file_path:
            loaded_data_B = None
            # Check if the file is a .npy file (NumPy array)
            if file_path.endswith(".npy"):
                loaded_data_B = np.load(file_path)
            elif file_path.endswith(".csv"):
                loaded_data_B = np.loadtxt(file_path, delimiter=",")
            elif file_path.endswith(".txt"):
                loaded_data_B = np.loadtxt(file_path)
            else:
                print("Unsupported file format")
                return
        
        self.beam_B_correction_data = loaded_data_B
        save_phase_file("beam_B_phase_file", file_path)
    

    def update_value(self):
        
        try:
            self.user_values = [float(box.text()) for box in self.inputs]  # Read input values
        except ValueError:
            return  # Stop if any input is invalid
        
        beamA_phase_tilt = generate_phase_tilt(rows, cols, self.user_values[0], self.user_values[1], self.button_states[0], self.button_states[1]) 
        beamB_phase_tilt = generate_phase_tilt(rows, cols, self.user_values[2], self.user_values[3], self.button_states[2], self.button_states[3])
        
        beamA_HG_phase, beamA_HG_amplitude = HG_mode(cols, rows, self.user_values[4], self.user_values[5], self.user_values[8], self.user_values[9], self.user_values[12], self.user_values[13])
        beamB_HG_phase, beamB_HG_amplitude = HG_mode(cols, rows, self.user_values[6], self.user_values[7], self.user_values[10], self.user_values[11], self.user_values[14], self.user_values[15])
        
        global_amplitudes = np.array([self.user_values[16] , self.user_values[17]])
        global_amplitudes = global_amplitudes/ np.max(global_amplitudes)

        beamA_amplitude = beamA_HG_amplitude * global_amplitudes[0]
        beamB_amplitude = beamB_HG_amplitude * global_amplitudes[1]
                
        global_phase_A = (self.user_values[18]/100)*2*np.pi  
        global_phase_B = (self.user_values[19]/100)*2*np.pi 

        if self.clear_beam_A_correction_flag == True:
            self.beam_A_correction_data = np.zeros_like(beamA_phase_tilt) # clear the correction

        if self.clear_beam_B_correction_flag == True:
            self.beam_B_correction_data = np.zeros_like(beamB_phase_tilt)
 
        beamA_phase = beamA_phase_tilt - self.beam_A_correction_data + beamA_HG_phase + global_phase_A
        beamB_phase = beamB_phase_tilt - self.beam_B_correction_data + beamB_HG_phase + global_phase_B

        beamAcomplex = beamA_amplitude * np.exp(1j * beamA_phase)
        beamBcomplex = beamB_amplitude * np.exp(1j * beamB_phase)

        combinedComplex = beamAcomplex + beamBcomplex 

        if getattr(self, "ref_cfg", None) and self.ref_cfg.get("enabled"):
            combinedComplex = combinedComplex + reference_field(beamAcomplex, beamBcomplex,
                                                                self.ref_cfg)
        
        amplitude_modulated_combined_phase = amp_mod_phase(combinedComplex) 
        plm_phase_map = (amplitude_modulated_combined_phase + np.pi) / (2*np.pi)

        self.clear_beam_A_correction_flag = False
        self.clear_beam_B_correction_flag = False

        if self.qwp_cal_flag:
            self.qwp_cal_flag = False
            amp_A, amp_B = self.user_values[16], self.user_values[17]
            try:
                if amp_B == 0 and amp_A != 0:
                    qwp_calibration(self, self.camera, phi_A_guess=93.9)                 # calibrate on A
                elif amp_A == 0 and amp_B != 0:
                    qwp_calibration(self, self.camera, phi_A_guess=0.4, channel="B")     # B's state
                else:
                    print("Show ONE channel only (other amplitude 0) and Bitpack first.")
            except Exception as e:
                print(f"QWP calibration failed: {e}")

        if self.polarisation_measurement_flag:
            self.polarisation_measurement_flag = False          # reset first
            print('Polarisation measurement using rotating linear polariser')
            try:
                fname, folder_name = pol_measure(
                    self.camera, global_amplitudes, '_Rotating linear polariser_',
                    self.camera.ExposureTimeAbs.GetValue(),
                    multiBeamFilePath=self.multibeam_file_path,
                    poincareBeamFilePath=self.poincare_file_path,
                    beam_phases=(self.user_values[18], self.user_values[19]))
            except Exception as e:
                print(f"Polarisation measurement failed: {e}")
                self.switch_to_free_streaming()
            else:
                self.save_gui_screenshot(os.path.join(folder_name, 'GUI screenshot.png'))
                try:
                    single_spot_pol_analysis(fname)
                except Exception as e:
                    print(f"Polarisation analysis skipped: {e}")

        if self.plough_pol_flag: 
            plough_pol()
            self.plough_pol_flag = False

        if self.big_spot_pol_flag: 
            big_spot_pol_analyser()
            self.big_spot_pol_flag = False

        if self.stokes_flag:
            self.stokes_flag = False
            try:
                stokes_measure(self.camera, global_amplitudes, 'Stokes',
                               self.camera.ExposureTimeAbs.GetValue(),
                               multiBeamFilePath=self.multibeam_file_path,
                               poincareBeamFilePath=self.poincare_file_path,
                               beam_phases=(self.user_values[18], self.user_values[19]))
            except Exception as e:
                print(f"Stokes measurement failed: {e}")
                self.switch_to_free_streaming()

        if self.plough_burst_flag:
            self.plough_burst_flag = False
            from PyQt5.QtWidgets import QInputDialog
            choice, ok = QInputDialog.getItem(
                self, 'Plough burst', 'Run:',
                ['Run plough burst', 'Calibrate plough (positions, A/B balance, phases)',
                 'Refine calibration from last burst', 'Calibrate analyser from last burst',
                 'Re-analyse last burst'], 0, False)
            try:
                if ok and choice.startswith('Calibrate plough'):
                    path = self.multibeam_file_path
                    if not path:
                        path, _ = QFileDialog.getOpenFileName(self, 'Plough spreadsheet', '',
                                                              'Excel files (*.xlsx *.xls)')
                    if path:
                        calibrate_plough(self, plm, camera, path)
                elif ok and choice.startswith('Refine'):
                    refine_calibration()
                elif ok and choice.startswith('Calibrate analyser'):
                    calibrate_analyser_from_burst()
                elif ok and choice.startswith('Re-analyse'):
                    reanalyse_burst()
                elif ok:
                    plough_burst(self, plm, camera)
            except Exception as e:
                import traceback
                traceback.print_exc()
                print(f'Plough burst stopped: {e}')
                self.switch_to_free_streaming()

        if self.grab_50_flag:
            print('Grab and save 50 images using current plm config')
            folder_name, offline_folder_name = grab_50_images(self.camera, 'grab50')
            filename = os.path.join(folder_name, 'GUI screenshot.png')
            self.save_gui_screenshot(filename)

            filename = os.path.join(offline_folder_name, 'GUI screenshot.png')
            self.save_gui_screenshot(filename)
            self.grab_50_flag = False

        if self.multibeam_flag:
            self.multibeam_flag = False
            combinedComplex, multibeam_file_path = load_multibeam_data(self)
            if combinedComplex is not None:
                self.multibeam_file_path = multibeam_file_path
                self.poincare_file_path = None
                plm_phase_map = (amp_mod_phase(combinedComplex) + np.pi) / (2 * np.pi)
                plm_frame = np.empty((numHolograms, M, N), dtype=np.float32)
                np.copyto(plm_frame, plm_phase_map[None, :, :])
                plm.pause_ui()
                try:
                    plm.bitpack_and_insert_gpu(plm_frame, 1)
                finally:
                    plm.resume_ui()
                plm.set_frame(1)
                time.sleep(0.2)
                plm.play(); plm.play()
                move_slider_to_not_attenuator(self)

            move_slider_to_not_attenuator(self)

        if self.poincare_beam_flag:
            plm.pause_ui()
            print('Entering Poincare Beam mode')
            combinedComplex, poincare_file_path = load_poincare(self)
            self.poincare_file_path = poincare_file_path
            self.poincare_file_path = poincare_file_path
            self.multibeam_file_path = None

            print('Poincare file path = ' + str(poincare_file_path))
            # intensity, field_ft = simulate_camera_image(combinedComplex , poincare_file_path)
            amplitude_modulated_combined_phase = amp_mod_phase(combinedComplex) 
            plm_phase_map = (amplitude_modulated_combined_phase + np.pi) / (2*np.pi)
            self.poincare_beam_flag = False

            plm_frame = np.empty((numHolograms, M, N), dtype=np.float32)
            np.copyto(plm_frame, plm_phase_map[None, :, :])
            plm.bitpack_and_insert_gpu(plm_frame, 1)

            plm.resume_ui()
            plm.set_frame(1)
            time.sleep(0.2)
            plm.play()
            plm.play()

        if self.multibeam_seq_flag:
            plm.pause_ui()
            print('Running selected multiBeam squence with HW triggering')
            multi_beam_seq_frame = multi_beam_seq(self)
            self.multibeam_seq_flag = False
            plm.bitpack_and_insert_gpu(multi_beam_seq_frame, 66)
            plm.resume_ui()
            plm.play()
            plm.play()
            time.sleep(0.2)

            # Here we setup the hardware triggered acquistion at 720 Hz (using PLM triggers) but remember that the Hardware triggered
            #button has to be pressed before pressing the multibeam sequence button
            time.sleep(0.1) 
            print("Sending TTL to Line 3...")
            self.task.start()  # Basler acquisition start trigger
            self.task.write(True)  
            time.sleep(0.05)  
            self.task.write(False)  
            time.sleep(0.05)  
            self.task.stop()

            grabResult = self.camera.RetrieveResult(1000, pylon.TimeoutHandling_ThrowException)

            #Hardware triggered acquistion starts here
            if grabResult.GrabSucceeded():
                print("TTL trigger received on Line 03.")
                grabResult.Release() 
            else:
                print("Timeout waiting for the first image.")
                self.camera.StopGrabbing()  
                self.camera.Close()
            
            self.camera.StopGrabbing()
            all_images = np.zeros((800, 90, 112), dtype=np.uint8)

            idx = 0 
            self.camera.MaxNumBuffer.Value = 25
            self.camera.TriggerSource.SetValue("Line1")  
            self.camera.TriggerSelector.SetValue("FrameStart")
            self.camera.TriggerMode.SetValue("On")  # Enable per-frame trigger
            
            self.camera.TriggerActivation.SetValue("RisingEdge")
            image_height = 90
            image_width = 112
            self.camera.Width.SetValue(image_width)
            self.camera.Height.SetValue(image_height)

            offset_x = 208
            offset_y = 128            
            self.camera.OffsetX.SetValue(offset_x)
            self.camera.OffsetY.SetValue(offset_y)

            self.camera.ExposureTimeAbs.SetValue(200)
            self.camera.StartGrabbingMax(800)
            last_frame_number = None

            while self.camera.IsGrabbing():
                grab_start = time.perf_counter_ns()  # Start timing grab
                grabResult = self.camera.RetrieveResult(1000, pylon.TimeoutHandling_ThrowException)
                grab_end = time.perf_counter_ns()
                if grabResult.GrabSucceeded():
                    frame_number = grabResult.GetBlockID()
                    
                    img = grabResult.Array
                    all_images[idx]=img                   
                else:
                    print("Error: ", grabResult.ErrorCode, grabResult.ErrorDescription)
                
                grab_time_us = (grab_end - grab_start)
                timing_data.append(grab_time_us)
                
                frame_number = grabResult.GetBlockID()
                
                if last_frame_number is not None and frame_number != last_frame_number + 1:
                    missed_triggers = frame_number - last_frame_number - 1
                    print(f"Warning: Missed {missed_triggers} trigger(s)!")
                        
                last_frame_number = frame_number  # Update last frame number
                grabResult.Release()
                idx=idx+1

                if idx==5:
                    plm.set_frame(66)
                    print('Multibeam seq started')
                    plm.play()
                    plm.play()

            self.camera_trigger_mode_button.setChecked(False)
            self.hardware_triggering_enabled = False
                       
            print('\nAll images acquired')
            folder_name = save_super_pixel_images(all_images, '_multibeam_seq')
            filename = os.path.join(folder_name, 'GUI screenshot.png')
            self.save_gui_screenshot(filename)
            self.switch_to_free_streaming()

        if self.multibeam_overlap_optimiser_flag:
            plm.pause_ui()
            print('Starting multibeam overlap optimiser')
            file_path = 'D:\PLM\plm python control\wrappers\multiBeamData_FLAT.xlsx'
            df = pd.read_excel(file_path)
            beamParameters = df.iloc[:, 3].values 
            beamParameterBlocks = []

            # Walk through the column in steps of 11 (10 data rows + 1 gap row)
            for i in range(0, len(beamParameters), 11):  
                chunk = beamParameters[i:i+10]
                if len(chunk) == 10 and not np.any(pd.isna(chunk)):
                    beamParameterBlocks.append(chunk)
            beamParameterBlocks = np.array(beamParameterBlocks)

            for beamNum in range(49):
                # beamParameterBlocks contains parameters for each 49 beams stored in 49 separate arrays
                print('Currently looking at Beam number ' + str(beamNum+1))
                chunk = beamParameterBlocks[beamNum]

                chunk[7] = 0.75 # Hoping all Beams will need a 0.75:1 amplitude ratio between Beams A and B

                beamA_phase_tilt = generate_phase_tilt(rows, cols, chunk[0], chunk[1], self.button_states[0], self.button_states[1]) 
                beamB_phase_tilt = generate_phase_tilt(rows, cols, chunk[2], chunk[3], self.button_states[2], self.button_states[3])

                relative_amplitudes = np.array([chunk[7],chunk[8]])

                max_val = np.max(relative_amplitudes)
                if max_val > 0:
                    relative_amplitudes = relative_amplitudes / max_val

                beamA_amplitude = beamA_HG_amplitude * relative_amplitudes[0]
                beamB_amplitude = beamB_HG_amplitude * relative_amplitudes[1]
                global_amplitude = chunk[9]
                # if abs(global_amplitude) < 1e-6:
                #     continue
                
                relative_phase_A = (chunk[4]/100)*2*np.pi  
                relative_phase_B = (chunk[5]/100)*2*np.pi
                #print('Relative Phase Beam A = ' + str(np.round(relative_phase_A,2)))

                global_phase = (chunk[6]/100)*2*np.pi

                beamA_phase = beamA_phase_tilt - self.beam_A_correction_data + beamA_HG_phase + relative_phase_A + global_phase
                beamB_phase = beamB_phase_tilt - self.beam_B_correction_data + beamB_HG_phase + relative_phase_B + global_phase
                beamAcomplex = beamA_amplitude * np.exp(1j * beamA_phase)
                beamBcomplex = beamB_amplitude * np.exp(1j * beamB_phase)
                combinedComplex = beamAcomplex + beamBcomplex 
                amplitude_modulated_combined_phase = amp_mod_phase(combinedComplex) 
                plm_phase_map = (amplitude_modulated_combined_phase + np.pi) / (2*np.pi)

                plm_frame = np.broadcast_to(plm_phase_map[:, :, None], (rows, cols, numHolograms)).astype(np.float32)
                plm_frame = np.transpose(plm_frame, (1, 0, 2)).copy(order='F')                        
                plm.bitpack_and_insert_gpu(plm_frame, 2)
                plm.resume_ui()
                plm.set_frame(2)
                time.sleep(0.2)
                plm.play()
                plm.play()

                # Update internal values of tilt and phase
                self.user_values[0] = chunk[0]
                self.user_values[1] = chunk[1]
                self.user_values[2] = chunk[2]
                self.user_values[3] = chunk[3]

                self.user_values[16] = chunk[7]
                self.inputs[16].setText(f"{self.user_values[16]:.2f}")

                self.user_values[18] = chunk[4]
                self.user_values[19] = chunk[5]

                # Update GUI for display
                for i in range(4):
                    self.inputs[i].setText(f"{self.user_values[i]:.4f}")
                self.inputs[18].setText(f"{chunk[4]:.1f}")
                self.inputs[19].setText(f"{chunk[5]:.1f}")

                print('Attempting to optimise overlap of Beam B with Beam A')
                newBxTilt , newByTilt , zero_phase = overlap_optimiser(self, plm, camera)
                # Update the GUI text boxes with the new values

                chunk[2] = newBxTilt
                chunk[3] = newByTilt
                chunk[4] = zero_phase

                # Update internal values of tilt and phase
                self.user_values[2] = chunk[2]
                self.user_values[3] = chunk[3]
                self.user_values[18] = chunk[4]

                # Update GUI for display
                for i in range(4):
                    self.inputs[i].setText(f"{self.user_values[i]:.4f}")
                self.inputs[18].setText(f"{chunk[4]:.1f}")

                file_path = 'D:\PLM\plm python control\wrappers\multiBeamData_FLAT_optimised.xlsx'
                df_opt = pd.read_excel(file_path, header=None, usecols="A:D")

                total_beams = 49
                rows_per_beam = 11
                required_rows = total_beams * rows_per_beam
                df_opt = df_opt.reindex(range(required_rows))
                start_index = 1 + beamNum * 11   # zero-indexed beamNum
                df_opt.iloc[start_index:start_index+10, 3] = chunk
                df_opt.to_excel(file_path, index=False, header=False)

            self.multibeam_overlap_optimiser_flag = False

        if self.multibeam_flatness_optimiser_flag:
            from numba import njit

            @njit
            def add_beams(acc, A_amp, A_phase, B_amp, B_phase, global_amp):
                rows, cols = A_amp.shape
                for i in range(rows):
                    for j in range(cols):
                        a = A_amp[i, j] * np.cos(A_phase[i, j]) + 1j * A_amp[i, j] * np.sin(A_phase[i, j])
                        b = B_amp[i, j] * np.cos(B_phase[i, j]) + 1j * B_amp[i, j] * np.sin(B_phase[i, j])
                        acc[i, j] += global_amp * (a + b)

            plm.pause_ui()
            print('\nEntering multibeam mode')
            file_path = self.multibeam_file_path
            df = pd.read_excel(self.multibeam_file_path)
            beam_numbers_column = df.iloc[:,1].values
            
            beamParameters = df.iloc[:, 3].values #.dropna().tolist() 
            beamParameterBlocks = []
            beam_numbers = []
            # Walk through the column in steps of 11 (10 data rows + 1 gap row)
            for i in range(0, len(beamParameters), 11):  
                chunk = beamParameters[i:i+10]
                if len(chunk) == 10 and not np.any(pd.isna(chunk)):
                    beamParameterBlocks.append(chunk)
                    beam_numbers.append(int(beam_numbers_column[i]))

            beamParameterBlocks = np.array(beamParameterBlocks)
                    
            beamA_HG_phase, beamA_HG_amplitude = HG_mode(cols, rows, self.user_values[4], self.user_values[5], self.user_values[8], self.user_values[9], self.user_values[12], self.user_values[13])
            beamB_HG_phase, beamB_HG_amplitude = HG_mode(cols, rows, self.user_values[6], self.user_values[7], self.user_values[10], self.user_values[11], self.user_values[14], self.user_values[15])

            finalCombined = np.zeros((rows, cols), dtype=np.complex128)
            for i, chunk in enumerate(beamParameterBlocks):
                print('Loading parameters for Spot: ' + str(int(beam_numbers[i])))

                beamA_phase_tilt = generate_phase_tilt(rows, cols, chunk[0], chunk[1], self.button_states[0], self.button_states[1]) 
                beamB_phase_tilt = generate_phase_tilt(rows, cols, chunk[2], chunk[3], self.button_states[2], self.button_states[3])

                relative_amplitudes = np.array([chunk[7],chunk[8]])

                max_val = np.max(relative_amplitudes)
                if max_val > 0:
                    relative_amplitudes = relative_amplitudes / max_val

                beamA_amplitude = beamA_HG_amplitude * relative_amplitudes[0]
                beamB_amplitude = beamB_HG_amplitude * relative_amplitudes[1]
                global_amplitude = chunk[9]
                if abs(global_amplitude) < 1e-6:
                    continue
                
                relative_phase_A = (chunk[4]/100)*2*np.pi  
                relative_phase_B = (chunk[5]/100)*2*np.pi
                #print('Relative Phase Beam A = ' + str(np.round(relative_phase_A,2)))

                global_phase = (chunk[6]/100)*2*np.pi

                beamA_phase = beamA_phase_tilt - self.beam_A_correction_data + beamA_HG_phase + relative_phase_A + global_phase
                beamB_phase = beamB_phase_tilt - self.beam_B_correction_data + beamB_HG_phase + relative_phase_B + global_phase

                add_beams(finalCombined, beamA_amplitude, beamA_phase, beamB_amplitude, beamB_phase, global_amplitude)
                finalCombined[np.abs(finalCombined) < 1e-6] = 0


            print('\nMultibeam file path = ' + str(file_path))
            amplitude_modulated_combined_phase = amp_mod_phase(finalCombined) 
            plm_phase_map = (amplitude_modulated_combined_phase + np.pi) / (2*np.pi)
            plm_frame = np.broadcast_to(plm_phase_map[:, :, None], (M, N, numHolograms)).astype(np.float32)
            plm_frame = np.transpose(plm_frame, (1, 0, 2)).copy(order='F')
                                        
            plm.bitpack_and_insert_gpu(plm_frame, 1)
            plm.resume_ui()
            plm.set_frame(1)
            time.sleep(0.2)
            plm.play()
            plm.play()
            move_slider_to_not_attenuator(self)

            print('Grab and save 50 images using current plm config')
            folder_name, offline_folder_name = grab_50_images(self.camera, 'grab50')

            n_spots = len(beamParameterBlocks)
            from findnCentroids import find_n_centroids
            beam_numbers, centroids, roi_sums = find_n_centroids(folder_name , n_spots)
            if len(roi_sums) != len(beamParameterBlocks):
                raise ValueError("Number of detected spots does not match beam file")

            roi_lookup = dict(zip(beam_numbers, roi_sums))
            print(roi_lookup)

            
            new_global_amplitudes=[]

            target = np.mean(list(roi_lookup.values()))

            for idx, chunk in enumerate(beamParameterBlocks):
                # This is the actual beam number from the Excel row we are looking at
                actual_beam_id = int(beam_numbers[idx]) 
                
                # Check if we actually have a camera measurement for THIS specific beam
                if actual_beam_id in roi_lookup:
                    measured_intensity = roi_lookup[actual_beam_id]
                    current_amp = chunk[9]

                    factor = (target / measured_intensity) ** 0.5  # 0.5 because intensity ∝ amplitude²
                    new_amp = current_amp * factor
                    new_amp = np.clip(new_amp, 0.5, 4)  # clip the amplitude directly, not the factor
                    
                    # Update the chunk
                    beamParameterBlocks[idx][9] = new_amp
                    
                    print(f"Spot {actual_beam_id}: Measured={measured_intensity:.1f}, Old Amp={current_amp:.3f}, New Amp={new_amp:.3f}")
                else:
                    print(f"Warning: Excel has Spot {actual_beam_id}, but it wasn't found in the image!")

                    # --- RENORMALISATION HERE ---
            amps = beamParameterBlocks[:, 9]
            beamParameterBlocks[:, 9] = amps / np.mean(amps)
            print(f"Post-renorm: mean={np.mean(beamParameterBlocks[:, 9]):.3f}, min={np.min(beamParameterBlocks[:, 9]):.3f}, max={np.max(beamParameterBlocks[:, 9]):.3f}")

            from openpyxl import load_workbook

            # 1. Load the workbook and identify the sheet
            wb = load_workbook(file_path)
            ws = wb.active 

            # 2. Create a map of {BeamNumber: StartingRow}
            # We scan Column B (index 2) to find where each beam block starts
            row_map = {}
            for row_idx in range(1, ws.max_row + 1):
                cell_val = ws.cell(row=row_idx, column=2).value
                # If we find a new Beam ID and it's not already in our map
                if isinstance(cell_val, (int, float)) and int(cell_val) not in row_map:
                    row_map[int(cell_val)] = row_idx

            # 3. Write the updated data back to the correct rows
            for idx, chunk in enumerate(beamParameterBlocks):
                bid = int(beam_numbers[idx])
                
                if bid in row_map:
                    start_row = row_map[bid]
                    # We write the 10 values into Column D (index 4)
                    for i, value in enumerate(chunk):
                        ws.cell(row=start_row + i, column=4).value = value
                    print(f"Successfully updated Spot {bid} starting at Excel row {start_row}")
                else:
                    print(f"Warning: Could not find Spot {bid} in Column B of the Excel file.")

            # 4. Save the file
            wb.save(file_path)

            print("\n--- Verification Check (Excel Read-Back) ---")
            wb_check = load_workbook(file_path, data_only=True)
            ws_check = wb_check.active
            
            for bid, s_row in row_map.items():
                # Global Amplitude is the 10th row in each block
                excel_amp = ws_check.cell(row=s_row + 9, column=4).value
                print(f"Verified Spot {bid}: Excel Global Amp = {excel_amp:.4f}")
            del df          
            self.multibeam_flatness_optimiser_flag = False

        if self.beam_A_phase_optimiser_49_beams_flag:
            print('\n Starting phase shifting Beam A in 49 beam mode')
            beam_A_phase_optimiser_49_beams(self, plm, camera)
            print('\n Finished phase shifting Beam A in 49 beam mode')
            self.beam_A_phase_optimiser_49_beams_flag = False

        if self.pol_analyse_49_beams_flag:
            print('\n Analysing polarisation of 49 beams')
            pol_analyse_49_beams()
            self.pol_analyse_49_beams_flag=False

        if self.multispot_pol_analysis_flag:
            print('\n Analysing polarisation of n spots')
            multispot_pol_analysis()
            self.multispot_pol_analysis_flag=False

        if self.tilt_mapping_flag:
            print('Running tilt map sequence \n')
            tilt_mapping(self, plm, camera)
            self.tilt_mapping_flag = False 

        if self.overlap_optimiser_flag:
            from PyQt5.QtWidgets import QInputDialog
            choice, ok = QInputDialog.getItem(
                self, 'Overlap Optimiser', 'Run:',
                ['Linear optimiser', 'Delay meter (5 min)', 'Photodiode validation',
                 'Reference spots on/off', 'Align reference spots', 'Phase calibration',
                 'Phase monitor (10 min)', 'Phase monitor + lock (60 min)'], 0, False)
            try:
                if not ok:
                    pass
                elif choice == 'Reference spots on/off':
                    self.ref_cfg['enabled'] = not self.ref_cfg.get('enabled', False)
                    save_ref_cfg(self.ref_cfg)
                    print(f"Reference spots {'ON' if self.ref_cfg['enabled'] else 'OFF'}")
                    QTimer.singleShot(0, self.bitpack_frames)      # rebuild + re-upload slot 0 AFTER this call
                elif choice == 'Align reference spots':
                    park_on_channel("D")
                    self.ref_cfg = align_references(self, plm, camera)
                    QTimer.singleShot(0, self.bitpack_frames)
                elif choice == 'Phase calibration':
                    park_on_channel("D")
                    self.ref_cfg = calibrate_phase(self, plm, camera)
                elif choice.startswith('Phase monitor'):
                    park_on_channel("D")
                    lock = 'lock' in choice
                    phase_monitor(self, plm, camera,
                                  duration_s=3600 if lock else 600,
                                  interval_s=5.0 if lock else 2.0, lock=lock)
                    if lock:                                       # slot 0 gets the final A phase
                        QTimer.singleShot(0, self.bitpack_frames)
                elif choice.startswith('Photodiode'):
                    validate_with_camera(
                        self.camera, n_frames=300, monitor=self.laser_monitor,
                        save_folder=os.path.join(os.getcwd(), 'Data', time.strftime('%Y_%m_%d'),
                                                 time.strftime('%H_%M_%S') + ' photodiode validation'))
                elif choice.startswith('Delay'):
                    delay_meter(self, plm, camera, duration_s=300)
                elif choice == 'Linear optimiser':
                    print('Optimising A+B to a linear state on the A/B bisector')
                    newBxTilt, newByTilt, zero_phase = linear_optimiser(
                        self, plm, camera, target="D",
                        cfg=OverlapConfig(bandwidth_nm=0.5, wavelength_nm=800.0, max_passes=1,
                                          params=("dnu_x", "dnu_y"), n_avg=10))
                    self.inputs[2].setText(f"{newBxTilt:.4f}")
                    self.inputs[3].setText(f"{newByTilt:.4f}")
                    self.inputs[18].setText(f"{zero_phase:.2f}")
            except Exception as e:
                import traceback
                traceback.print_exc()
                print(f'Stopped: {e}')
            finally:
                self.overlap_optimiser_flag = False

        if self.slider_flag:
            print('Slider')
            slider(self)
            self.slider_flag = False

        if self.amp_ramp_frame_flag:    
            from PyQt5.QtWidgets import QInputDialog
            choice, ok = QInputDialog.getItem(
                self, "Rotation", "Total rotation across 24 frames (deg):",
                ["180", "360", "720"], 1, False)
            total_rotation_deg = float(choice) if ok else 360.0

            plm.pause_ui()
            print(f'Bitpacking amplitude ramp frame ({total_rotation_deg:.0f} deg)')
            
            amp_ramp_scan_frame = amp_ramp_frame_generator_v2(
                            beamA_phase, beamB_phase, beamA_HG_amplitude, beamB_HG_amplitude,
                            total_rotation_deg=total_rotation_deg,
                            global_phase_A_pct=self.user_values[18],
                            global_phase_B_pct=self.user_values[19])

            print("amp_ramp_scan_frame = " + str(np.shape(amp_ramp_scan_frame)))
            plm.bitpack_and_insert_gpu(amp_ramp_scan_frame, 2)

            plm.resume_ui()
            plm.set_frame(2)
            time.sleep(0.2)
            plm.play()
            plm.play()

            # Here we setup the hardware triggered acquistion at 1.4 kHz (using PLM triggers) but remember that the Hardware triggered
            #button has to be pressed before pressing the amp ramp button
            time.sleep(0.1) 
            print("Sending TTL to Line 3...")
            self.task.start()  # Basler acquisition start trigger
            self.task.write(True)  
            time.sleep(0.05)  
            self.task.write(False)  
            time.sleep(0.05)  
            self.task.stop()

            grabResult = self.camera.RetrieveResult(1000, pylon.TimeoutHandling_ThrowException)

            #Hardware triggered acquistion starts here
            if grabResult.GrabSucceeded():
                print("TTL trigger received on Line 03.")
                grabResult.Release() 
            else:
                print("Timeout waiting for the first image.")
                self.camera.StopGrabbing()  
                self.camera.Close()
            
            self.camera.StopGrabbing()
            all_images = np.zeros((800, 90, 112), dtype=np.uint8)

            idx = 0 
            self.camera.MaxNumBuffer.Value = 25
            self.camera.TriggerSource.SetValue("Line1")  
            self.camera.TriggerSelector.SetValue("FrameStart")
            self.camera.TriggerMode.SetValue("On")  # Enable per-frame trigger
            self.camera.TriggerActivation.SetValue("RisingEdge")

            image_height = 90
            image_width = 112
            self.camera.Width.SetValue(image_width)
            self.camera.Height.SetValue(image_height)

            # Centre the ROI on the most recently found centroid
            if self.centroid_x is None or self.centroid_y is None:
                print("Warning: No beam centroid found — falling back to default offsets. "
                      "Run free-streaming and 'Grab Centroid' first.")
                offset_x, offset_y = 208, 150
            else:
                print(f"Using centroid: x={self.centroid_x}, y={self.centroid_y}")
                offset_x, offset_y = hardware_trigger_roi_offset(
                    self.centroid_x, self.centroid_y,
                    roi_width=image_width,
                    roi_height=image_height,
                )
                print(f"Computed offsets: x={offset_x}, y={offset_y}")

            self.camera.OffsetX.SetValue(offset_x)
            self.camera.OffsetY.SetValue(offset_y)

            self.camera.ExposureTimeAbs.SetValue(200)
            self.camera.StartGrabbingMax(800)
            last_frame_number = None

            tick_freq = self.camera.GevTimestampTickFrequency.Value  # Hz
            last_timestamp = None
            # Store: [frame_idx, blockID, timestamp_ticks, delta_t_seconds]
            timing_log = np.zeros((800, 4), dtype=np.float64)

            while self.camera.IsGrabbing():
                grab_start = time.perf_counter_ns()  # Start timing grab
                grabResult = self.camera.RetrieveResult(1000, pylon.TimeoutHandling_ThrowException)
                grab_end = time.perf_counter_ns()
                if grabResult.GrabSucceeded():
                    frame_number = grabResult.GetBlockID()
                    timestamp = grabResult.TimeStamp
                    
                    img = grabResult.Array
                    all_images[idx]=img
                    # Compute frame-to-frame time
                    if last_timestamp is not None:
                        dt = (timestamp - last_timestamp) / tick_freq
                    else:
                        dt = np.nan  # first frame has no previous

                    # Store everything
                    timing_log[idx, 0] = idx
                    timing_log[idx, 1] = frame_number
                    timing_log[idx, 2] = timestamp
                    timing_log[idx, 3] = dt
                    last_timestamp = timestamp

                else:
                    print("Error: ", grabResult.ErrorCode, grabResult.ErrorDescription)
                
                grab_time_us = (grab_end - grab_start)
                timing_data.append(grab_time_us)
                
                frame_number = grabResult.GetBlockID()
                
                if last_frame_number is not None and frame_number != last_frame_number + 1:
                    missed_triggers = frame_number - last_frame_number - 1
                    print(f"Warning: Missed {missed_triggers} trigger(s)!")
                        
                last_frame_number = frame_number  # Update last frame number
                grabResult.Release()
                idx=idx+1

                if idx==5:
                    plm.set_frame(2)
                    print('Amplitude ramp started')
                    plm.play()
                    plm.play()

            self.camera_trigger_mode_button.setChecked(False)
            self.hardware_triggering_enabled = False
                       
            print('\nAll images acquired')
            folder_name = save_super_pixel_images(all_images, '_Amp ramp')
            src = 'amp_ramp_settings.txt'
            if os.path.exists(src):
                shutil.move(src, os.path.join(folder_name, 'amp_ramp_settings.txt'))

            timing_file = os.path.join(folder_name, "timing_data.csv")
            header = "frame_idx,blockID,timestamp_ticks,delta_t_seconds"
            timing_log_clean = timing_log.copy()
            timing_log_clean[np.isnan(timing_log_clean[:, 3]), 3] = 0.0

            np.savetxt(timing_file,timing_log_clean,delimiter=",",header=header,comments='',fmt="%.6e")
            # np.savetxt(timing_file, timing_log, delimiter=",", header=header, comments='')
            print(f"Timing data saved to: {timing_file}")

            filename = os.path.join(folder_name, 'GUI screenshot.png')
            self.save_gui_screenshot(filename)
            self.switch_to_free_streaming()
            self.amp_ramp_frame_flag = False

        if self.phase_scan_frame_flag:
            if camera.IsGrabbing():
                camera.StopGrabbing()

            camera.TriggerMode.SetValue("Off")  # free run
            camera.StartGrabbingMax(1)

            grab_result = camera.RetrieveResult(
                5000, pylon.TimeoutHandling_ThrowException
            )

            if grab_result.GrabSucceeded():
                img = grab_result.Array
            else:
                img = None
            grab_result.Release()
            camera.StopGrabbing()

            self.centroid_x, self.centroid_y = baslerCentroid(img, 3, 5)
            print('XY centroid = ' + str(self.centroid_x) + ' ' + str(self.centroid_y) + ' pix')

            roi_size = 64
            half_roi = roi_size // 2
            cx, cy = int(self.centroid_x), int(self.centroid_y)

            # Make sure ROI is within bounds
            xmin = max(cx - half_roi, 0)
            xmax = min(cx + half_roi, 512)
            ymin = max(cy - half_roi, 0)
            ymax = min(cy + half_roi, 512)

            roi_slice = (slice(ymin, ymax), slice(xmin, xmax))
            zero_phase = find_global_phase_minimum_2(
            self, plm, camera, 0, 0, 0, 0, rows, cols, images_per_batch=10, roi_slice=roi_slice)
            self.phase_scan_frame_flag = False
                
        if self.bitpack_enabled:
            plm.pause_ui()        
            for i in range(1):
                print('\nBitpacking frame ' + str(i+1))

                plm_frame = np.empty((numHolograms, M, N), dtype=np.float32)
                np.copyto(plm_frame, plm_phase_map[None, :, :])
                print("plm frame size = "+ str(np.shape(plm_frame)))
                plm.bitpack_and_insert_gpu(plm_frame, i)

                plm.resume_ui()

            plm.set_frame(0)
            self.bitpack_enabled = False
            time.sleep(0.2)
            plm.play()
            plm.play()

        if self.hardware_triggering_enabled:
            enable_hardware_trigger(self)

        if self.beam_A_SP_scan_enabled or self.beam_B_SP_scan_enabled or self.beam_A_complex_field_measurement_enabled or self.beam_B_complex_field_measurement_enabled:
            
            if self.centroid_x is None or self.centroid_y is None:
                print("Warning: No beam centroid found. Please run free-streaming first to locate the beam.")
                self.switch_to_free_streaming()
                return

            plm.set_frame(60) #choose any empty frame to make sure camera not exposed whilst frames are bitpacked
            self.slider_position = "Attenuator"  
            slider(self) 
            time.sleep(1)
            plm.pause_ui()
            if self.beam_A_SP_scan_enabled:
                phase_tilt = (beamA_phase_tilt % (2*np.pi)) / (2*np.pi)
            elif self.beam_B_SP_scan_enabled:
                phase_tilt = (beamB_phase_tilt % (2*np.pi)) / (2*np.pi)
            elif self.beam_A_complex_field_measurement_enabled:
                phase_tilt = plm_phase_map
                print('\n Attempting complex field measurement for Beam A')
            elif self.beam_B_complex_field_measurement_enabled:
                phase_tilt = plm_phase_map
                print('\n Attempting complex field measurement for Beam B')

            phase_tilt = phase_tilt.astype(np.float32)   
            print('\n Compiling super pixel frames - this takes about 25 seconds')         

            sPix_phase, nx_sPix, ny_sPix = super_pixel_set_numba(64, 64, phase_tilt, 4)
            print(f"sPix_phase shape: {sPix_phase.shape}")

            # Pad so that (n_slices + 24 init slices) is divisible by 24
            n_init_slices = 24
            n_slices = sPix_phase.shape[2]
            total = n_slices + n_init_slices
            remainder = total % 24
            if remainder != 0:
                pad = 24 - remainder
                sPix_phase = np.concatenate(
                    [sPix_phase, np.zeros((sPix_phase.shape[0], sPix_phase.shape[1], pad), dtype=sPix_phase.dtype)],
                    axis=2
                )
                print(f"Padded sPix_phase by {pad} slices → new shape: {sPix_phase.shape}")

            sPix_phase_init = super_pixel_set_init(phase_tilt, sPix_phase)
            print(f"sPix_phase_init shape: {sPix_phase_init.shape}")  # should now be divisible by 24

            SP_frames = super_pixel_frames(sPix_phase_init)
            # SP_frames = SP_frames.astype(np.float32)
            superPixelFrames = SP_frames
            print("SP_frames shape = "+ str(np.shape(SP_frames)))


            H, W = phase_tilt.shape
            # numHolograms = 24
            # plm_frame = np.empty((numHolograms, H, W), dtype=np.float32)

            for i in range(SP_frames.shape[0]):
                print('\n Bitpacking super Pixel frame ' + str(i+1))
                plm_frame = SP_frames[i , :, :, :]
                plm_frame = np.ascontiguousarray(np.transpose(plm_frame, (2, 0, 1)), dtype=np.float32)
                # print("plm_frame shape = "+ str(np.shape(plm_frame)))
                plm.bitpack_and_insert_gpu(plm_frame, i)

            plm.resume_ui()
            plm.play()
            plm.play()
            sequence = np.arange(MAX_FRAMES, dtype=np.uint8)
            plm.set_frame_sequence(sequence)

            
            time.sleep(0.1)
            print("Sending TTL to Line 3...")
            self.task.start()  # Basler acquisition start trigger
            self.task.write(True)  
            time.sleep(0.05)  
            self.task.write(False)  
            time.sleep(0.05)  
            self.task.stop()
            time.sleep(0.1)

            grabResult = self.camera.RetrieveResult(1000, pylon.TimeoutHandling_ThrowException)

            #Hardware triggered acquistion starts here
            if grabResult.GrabSucceeded():
                print("TTL trigger received on Line 03.")
                grabResult.Release() 
                plm.play()
                plm.play()
            else:
                print("Timeout waiting for the first image.")
                self.camera.StopGrabbing()  # Important: Stop grabbing before reconfiguring.
                self.camera.Close()
            
            self.camera.StopGrabbing()
            self.image_height = 90
            self.image_width = 112
            all_images = np.zeros((self.countOfImagesToGrab, self.image_height, self.image_width), dtype=np.uint8)
            
            idx = 0 
            self.camera.MaxNumBuffer.Value = 25
            self.camera.TriggerSource.SetValue("Line1")  
            self.camera.TriggerSelector.SetValue("FrameStart")
            self.camera.TriggerMode.SetValue("On")  # Enable per-frame trigger
            
            self.camera.TriggerActivation.SetValue("RisingEdge")
            self.camera.Width.SetValue(self.image_width)
            self.camera.Height.SetValue(self.image_height)

            
            print(f"Using centroid: x={self.centroid_x}, y={self.centroid_y}")
            offset_x, offset_y = hardware_trigger_roi_offset(self.centroid_x, self.centroid_y,
                                                              roi_width=self.image_width,
                                                              roi_height=self.image_height)
            print(f"Computed offsets: x={offset_x}, y={offset_y}")

            # offset_x = 208
            # offset_y = 150 
            print("Offset_x = " + str(offset_x))
            print("Offset_y = " + str(offset_y))
            self.camera.OffsetX.SetValue(offset_x)
            self.camera.OffsetY.SetValue(offset_y)

            self.camera.ExposureTimeAbs.SetValue(200)
            self.camera.StartGrabbingMax(self.countOfImagesToGrab)
            last_frame_number = None

            while self.camera.IsGrabbing():
                grab_start = time.perf_counter_ns()  # Start timing grab
                grabResult = self.camera.RetrieveResult(5000, pylon.TimeoutHandling_ThrowException)
                grab_end = time.perf_counter_ns()
                if grabResult.GrabSucceeded():
                    frame_number = grabResult.GetBlockID()
                    
                    img = grabResult.Array
                    all_images[idx]=img                   
                else:
                    print("Error: ", grabResult.ErrorCode, grabResult.ErrorDescription)
                
                grab_time_us = (grab_end - grab_start)
                timing_data.append(grab_time_us)
                
                frame_number = grabResult.GetBlockID()
                
                if last_frame_number is not None and frame_number != last_frame_number + 1:
                    missed_triggers = frame_number - last_frame_number - 1
                    print(f"Warning: Missed {missed_triggers} trigger(s)!")
                        
                last_frame_number = frame_number  # Update last frame number
                grabResult.Release()
                idx=idx+1
                #print(idx)

                if idx==5:
                    plm.start_sequence(MAX_FRAMES)
                    print('plm sequence started')
                    plm.play()
                    plm.play()

            self.camera_trigger_mode_button.setChecked(False)
            self.hardware_triggering_enabled = False
                       
            print('\nAll images acquired')

            if self.beam_A_SP_scan_enabled:
                saveFolder = save_super_pixel_images(all_images, '_Beam A')
                filename = os.path.join(saveFolder, 'superpixelframes.npy') 
                # np.save(filename , superPixelFrames[:5])
                wavefront_correction(all_images, saveFolder, '_Beam A')

            elif self.beam_B_SP_scan_enabled:
                saveFolder = save_super_pixel_images(all_images, '_Beam B')
                wavefront_correction(all_images, saveFolder, '_Beam B')

            elif self.beam_A_complex_field_measurement_enabled:
                saveFolder = save_super_pixel_images(all_images, '_Beam A complex field')
                wavefront_correction(all_images, saveFolder, '_Beam A complex field')

            elif self.beam_B_complex_field_measurement_enabled:
                saveFolder = save_super_pixel_images(all_images, '_Beam B complex field')
                wavefront_correction(all_images, saveFolder, '_Beam B complex field')
            

            self.beam_A_SP_scan_enabled= False
            self.beam_B_SP_scan_enabled= False
            self.beam_A_complex_field_measurement_enabled = False
            self.beam_B_complex_field_measurement_enabled = False
            self.switch_to_free_streaming()

        

        if self.zoom_enabled:
            center_x, center_y = 800 // 2, 1358 // 2
            delta = 30
            zoomed_array = plm_phase_map[center_x - delta:center_x + delta, center_y - delta:center_y + delta]  
            self.ax1.clear()
            
            self.ax1.imshow(zoomed_array, cmap='viridis', aspect='equal')
            self.ax1.axis('off')
            
        else:
            self.ax1.clear()
            
            self.ax1.imshow(plm_phase_map  , cmap='viridis', aspect='equal')
            # self.ax1.set_title("PLM hologram")
            self.ax1.axis('off')
        
               
        self.canvas1.draw()
            
        global plm_hologram
        plm_hologram = plm_phase_map # This allows the plm phase map to be analysed after the GUI has closed. 
    
    def update_camera_feed(self):
       #"""Fetches a new frame from the Basler camera and updates the GUI."""
        if not self.hardware_triggering_enabled and self.camera.IsGrabbing():
            grab_result = self.camera.RetrieveResult(50000, pylon.TimeoutHandling_ThrowException)

            if grab_result.GrabSucceeded():
                try:
                    if grab_result.PixelType == pylon.PixelType_Mono8:
                        img = grab_result.Array
                        peak = int(img.max())

                    else:
                        print(f"Unsupported pixel format: {grab_result.PixelType}")
                        grab_result.Release()
                        return
                except Exception as e:
                    print("Error reading grab result:", e)
                    grab_result.Release()
                    return
                # img = grab_result.Array               
              
                if self.grab_centroid_enabled: 
                   self.centroid_x, self.centroid_y = baslerCentroid(img, 3, 5)
                   print('XY centroid = ' + str(self.centroid_x) + ' ' + str(self.centroid_y) + ' pix')
                   self.grab_centroid_enabled = False

                if self.img_zoom_enabled and self.centroid_x is not None:
                    zoomed_image_half_size = 40
                    img = img[self.centroid_y - zoomed_image_half_size : self.centroid_y + zoomed_image_half_size ,self.centroid_x - zoomed_image_half_size : self.centroid_x + zoomed_image_half_size]  
                    self.ax2.clear()
                    self.ax2.imshow(img, cmap='gray')  
                    self.ax2.axis('off')
                    self.ax2.set_title(f"peak {peak} DN", fontsize=11, fontweight='bold',
                    color='red' if peak >= 250 else ('orange' if peak >= 220 else 'white'))

                    self.ax3.set_visible(True)    
                    self.ax3.set_axis_on()               
                   
                    rectangle_half=10
                   
                    height, width = img.shape
                    rect_x_coord = width // 2 - rectangle_half
                    rect_y_coord = height // 2 - rectangle_half
                   
                    rect_end_x = rect_x_coord + int(2*rectangle_half)
                    rect_end_y = rect_y_coord + int(2*rectangle_half)
                   
                    roiRect = patches.Rectangle((rect_x_coord, rect_y_coord), int(rectangle_half*2), int(rectangle_half*2),  linewidth=1, edgecolor='r', facecolor='none')
                    backgroundRect = patches.Rectangle((int(rect_x_coord-2*rectangle_half), rect_y_coord), int(rectangle_half*2), int(rectangle_half*2), linewidth=1, edgecolor='b', facecolor='none')
                    self.ax2.add_patch(roiRect)
                    self.ax2.add_patch(backgroundRect) 
                  
                    self.ax3.set_xlim(0, 200)
                    self.ax3.set_ylim(10, 2e4) 
                    self.ax3.set_yscale('log')
                   
                    image_sum = float(np.sum(img[rect_y_coord : rect_end_y , rect_x_coord : rect_end_x]))
                    background_sum = float(np.sum(img[rect_y_coord : rect_end_y , rect_x_coord-int(2*rectangle_half) : rect_end_x-int(2*rectangle_half)])) 
                   
                    self.xdata.append(self.zoom_counter)
                    self.ydata.append(image_sum-background_sum)
                    self.ax3.tick_params(axis='x', labelsize=6)  
                    self.ax3.tick_params(axis='y', labelsize=6)                   
                   
                    self.line.set_xdata(range(len(self.xdata)))
                    self.line.set_ydata(self.ydata)

                    self.ax3.relim()
                    self.ax3.autoscale_view()      
                    pixSum=np.array(self.ydata)
                    if len(pixSum) >= 2:
                        mean_val = np.mean(pixSum[-10:-1])
                    else:
                        mean_val = 0
                    self.ax3.set_title(str(np.round(mean_val)), fontsize = 12, fontweight='bold' )
                    self.zoom_counter += 1  
                    self.canvas2.draw() 
                  
                   
                else:
                    self.ax2.clear()
                    self.ax2.imshow(img, cmap='gray')  
                    self.ax2.axis('off')
                    self.ax2.set_title(f"peak {peak} DN", fontsize=11, fontweight='bold',
                    color='red' if peak >= 250 else ('orange' if peak >= 220 else 'white'))

                    height, width = img.shape
                    border = patches.Rectangle((-0.5,-0.5), width+1, height+1, linewidth=4, edgecolor = 'magenta', facecolor = 'none')
                    self.ax2.add_patch(border)

                    self.ax3.set_axis_off()  # Turn off the axis (no ticks, no labels)
                    self.ax3.set_visible(False) 
                    
                    self.canvas2.draw()  


                grab_result.Release()

               

    # def closeEvent(self, event):
    #     """Gracefully stops the camera when the window is closed."""
    #     self.camera.StopGrabbing()
    #     self.camera.Close()
    #     event.accept()
    def update_daq_reading(self):
        """Live photodiode trace (mean of the last 100 ms)."""
        if getattr(self, "laser_monitor", None) is None:
            return
        try:
            v = self.laser_monitor.latest(0.1)
            t = time.time() - self.daq_t0
            self.daq_times.append(t)
            self.daq_volts.append(v)
            self.daq_label.setText(f"Photodiode: {v:.4f} V")
            t_rel = [tt - t for tt in self.daq_times]
            self.daq_line.set_data(t_rel, list(self.daq_volts))
            vmin, vmax = min(self.daq_volts), max(self.daq_volts)
            pad = max(0.05, 0.1 * (vmax - vmin))
            self.daq_ax.set_ylim(vmin - pad, vmax + pad)
            self.daq_canvas.draw()
        except Exception as e:
            print(f"Photodiode read failed: {e}")

    def closeEvent(self, event):
        """Gracefully stops the camera and photodiode monitor when the window is closed."""
        self.camera.StopGrabbing()
        self.camera.Close()
        if getattr(self, "laser_monitor", None) is not None:
            try:
                self.daq_timer.stop()
                self.laser_monitor.stop()
            except Exception as e:
                print(f"Photodiode shutdown warning: {e}")
        event.accept()

# Run the application
if __name__ == '__main__':
    app = QApplication(sys.argv)
    window = InteractiveGUI()
    window.show()
    app.exec_()
    app.quit()
   
plm.cleanup()

plt.close('all')
matplotlib.use('QtAgg')
