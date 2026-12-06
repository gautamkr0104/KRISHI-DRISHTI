<!-- ======================================================================= -->
<!--   KRISHI-DRISHTI (कृषि-दृष्टि) — MOBILE-FIRST ANIMATED README PREVIEW   -->
<!-- ======================================================================= -->

<div align="center">

<!-- 1. ANIMATED WAVING GRADIENT HERO HEADER -->
<img src="https://capsule-render.vercel.app/api?type=waving&color=0:04120B,45:0D4A2E,100:00E676&height=210&section=header&text=KRISHI-DRISHTI&fontSize=44&fontColor=FFFFFF&fontAlignY=38&desc=Offline%20Edge-AI%20Plant%20Pathology%20Wand&descAlignY=60&descSize=17&animation=fadeIn" width="100%" alt="KRISHI-DRISHTI Banner"/>

<!-- 2. ANIMATED TYPING SVG #1: HERO TICKER -->
<a href="https://github.com/gautamkr0104/KRISHI-DRISHTI">
  <img src="https://readme-typing-svg.demolab.com?font=JetBrains+Mono&weight=700&size=18&duration=2500&pause=800&color=00E676&center=true&vCenter=true&width=440&height=42&lines=100%25+Offline+Edge-AI+Screening;Zero+Cloud+%7C+Zero+App+Install;6-Stage+Safety+Validation+Filter;Built+for+%E2%82%B91%2C480+INR+(%2418+USD)" width="100%" alt="Hero Typing Animation"/>
</a>

<br/>

<!-- 3. LIVE GITHUB METRIC & TECH STACK BADGES -->
[![CI](https://github.com/gautamkr0104/KRISHI-DRISHTI/actions/workflows/ci.yml/badge.svg)](https://github.com/gautamkr0104/KRISHI-DRISHTI/actions/workflows/ci.yml)
<br/>
[![ESP32](https://img.shields.io/badge/ESP32-CAM%20%2B%20DevKit-00E676?style=for-the-badge&logo=espressif&logoColor=white)](#-architecture-mobile-friendly-vertical-flow)
[![TFLite](https://img.shields.io/badge/TFLite-MobileNetV3-FF6F00?style=for-the-badge&logo=tensorflow&logoColor=white)](#-verified-benchmarks)
[![SoftAP](https://img.shields.io/badge/Mesh-Offline%20SoftAP-00B4D8?style=for-the-badge&logo=wifi&logoColor=white)](#-architecture-mobile-friendly-vertical-flow)
[![BOM](https://img.shields.io/badge/BOM-%E2%82%B91%2C480%20INR-FFD600?style=for-the-badge)](#-interactive-specs-tap-to-expand)
[![License](https://img.shields.io/badge/License-Source%20Available-6366F1?style=for-the-badge)](LICENSE)

<br/>

<!-- ANIMATED RAINBOW PULSE DIVIDER -->
<img src="https://user-images.githubusercontent.com/73097560/115834477-dbab4500-a447-11eb-908a-139a6edaec5c.gif" width="100%" alt="Animated Divider"/>

</div>

## 🚨 The Crisis & Our Solution

<div align="center">
  <img src="https://readme-typing-svg.demolab.com?font=Fira+Code&weight=600&size=15&duration=2600&pause=900&color=FF7043&center=true&vCenter=true&width=440&height=34&lines=35%25-70%25+Crop+Loss+to+Foliar+Blights;80%25+Rural+Fields+Lack+4G%2F5G+Signal;Lab+PCR+Takes+7-10+Days+(%E2%82%B925%2C000%2B)" width="100%" alt="Problem Ticker"/>
</div>

Smallholder farmers (< 2 hectares) lose **35%–70%** of tomato and potato harvests to **Late Blight** (*Phytophthora infestans*) and **Early Blight** (*Alternaria solani*). Cloud AI apps fail in rural cellular dead zones.

**KRISHI-DRISHTI** replaces ₹25,000+ lab tests with a **₹1,480 INR offline hardware triad** that screens leaves on-site in **milliseconds** and tracks canopy microclimate **before** spores germinate.

<div align="center">
  <img src="https://user-images.githubusercontent.com/73097560/115834477-dbab4500-a447-11eb-908a-139a6edaec5c.gif" width="100%" alt="Animated Divider"/>
</div>

## ⚡ Architecture (Mobile-Friendly Vertical Flow)

<div align="center">
  <img src="https://readme-typing-svg.demolab.com?font=Fira+Code&weight=600&size=15&duration=2400&pause=800&color=00E5FF&center=true&vCenter=true&width=440&height=34&lines=GPIO+27+Trigger+-%3E+SoftAP+192.168.4.1;OV5640+Capture+-%3E+MobileNetV3+WASM%2FPy;6-Gate+Check+-%3E+128x64+OLED+Carousel" width="100%" alt="Pipeline Ticker"/>
</div>

```mermaid
flowchart TD
<<<<<<< HEAD
    A["👆 1. Farmer Presses GPIO 27 Trigger"] --> B["📷 2. ESP32-CAM Head<br/>OV2640/OV5640 + Flash + 8cm Shroud<br/>SoftAP: 192.168.4.1"]
=======
    A["👆 1. Farmer Presses GPIO 27 Trigger"] --> B["📷 2. ESP32-CAM Head<br/>OV2640/OV5640/GC2145 + Shroud<br/>SoftAP: 192.168.4.1"]
>>>>>>> 793ec79 (chore(benchmarks): update model, firmware, and verified Round-11b benchmarks (58/60, 98% OOD))
    B --> C["📱 3. Pocket AI Engine<br/>Any Phone Browser (WASM) or Python<br/>MobileNetV3 + 6-Gate Filter"]
    D["🌡️ 4. DHT11 Canopy Probe<br/>GPIO 18 Temp + RH%"] --> E["📟 5. Handheld Wand OLED<br/>Diagnosis + Dual-Tier Cure<br/>128x64 5-Page Carousel"]
    C --> E
    style A fill:#0C2B1D,stroke:#00E676,color:#FFFFFF
    style B fill:#06283D,stroke:#00E5FF,color:#FFFFFF
    style C fill:#1B0B33,stroke:#D500F9,color:#FFFFFF
    style D fill:#2C1E04,stroke:#FFD600,color:#FFFFFF
    style E fill:#0B2519,stroke:#00E676,color:#FFFFFF
```

<div align="center">
  <img src="https://user-images.githubusercontent.com/73097560/115834477-dbab4500-a447-11eb-908a-139a6edaec5c.gif" width="100%" alt="Animated Divider"/>
</div>

## 🛡️ 6-Stage Safety Filter

<div align="center">
  <img src="https://readme-typing-svg.demolab.com?font=Fira+Code&weight=600&size=15&duration=2500&pause=800&color=D500F9&center=true&vCenter=true&width=440&height=34&lines=Blocks+Palms%2C+Soil+%26+White+Paper;Blocks+Flat+Green+Chart+Paper;Outputs+RETAKE+Instead+of+Hallucination" width="100%" alt="Safety Gate Ticker"/>
</div>

| Gate | Rule | Blocks |
| :--- | :--- | :--- |
| **1. Void** | Dark fraction `<= 0.35` | Night flash voids |
| **2. Foliar** | ExG ratio `>= 0.20` | Palms, faces, soil, sky |
| **3. Veins** | Sobel energy `>= 3.20` | Flat green paper |
| **4. Conf** | Top-1 prob `>= 0.50` | Noisy captures |
| **5. Margin** | Top1 - Top2 `>= 0.12` | Ambiguous lesions |
| **6. Entropy** | $H \le 1.20\text{ nats}$ | Unknown weeds |

<div align="center">
  <img src="https://user-images.githubusercontent.com/73097560/115834477-dbab4500-a447-11eb-908a-139a6edaec5c.gif" width="100%" alt="Animated Divider"/>
</div>

## 🌡️ Predictive Disease Triangle

$$\mathbf{\text{Outbreak}} = \mathbf{\text{Host}} + \mathbf{\text{Pathogen}} + \mathbf{\text{Microclimate}}$$

The **DHT11** (`GPIO 18`) + `MicroclimateTracker` tracks **Wallin/Hyre risk hours** ($\text{RH} \ge 85\%$, $15^\circ\text{C}–24.5^\circ\text{C}$ for $> 6\text{ hrs}$) to warn farmers **before** necrosis spreads, decaying risk at `2x` during dry spells.

<div align="center">
  <img src="https://user-images.githubusercontent.com/73097560/115834477-dbab4500-a447-11eb-908a-139a6edaec5c.gif" width="100%" alt="Animated Divider"/>
</div>

## 📊 Verified Benchmarks

<div align="center">
  <img src="https://readme-typing-svg.demolab.com?font=Fira+Code&weight=600&size=15&duration=2400&pause=800&color=FFD600&center=true&vCenter=true&width=440&height=34&lines=2.20+MB+Float16+Dual-Head+Model;98.31%25+Accepted+(96.67%25+Strict);98.0%25+Unseen+2MP+OOD+Rejection" width="100%" alt="Benchmarks Ticker"/>
</div>

| Metric | Result |
| :--- | :--- |
| **TFLite Model** | **2.20 MB** (`2,303,708` bytes, Float16 Dual-Head, Float32 I/O) |
| **Inference Speed** | **6.65 ms mean** (Host CPU XNNPACK Reference, `bench60`) |
| **60-Specimen Test** | **96.67% Strict (58/60)** / **98.31% Accepted (58/59)** |
| **Field & Non-Leaf OOD** | **100% Blocked** (`4/4` field OOD + palms, walls, sky, skin) |
| **Unseen `<=2MP` Shrub OOD** | **98.0% Blocked (49/50)** · **`8/8` OOD** on ESP32 `GC2145` scans |
| **Battery Life** | **38+ Hours** (10,000 mAh power bank) |

## 📦 Interactive Specs (Tap to Expand)

<details>
<summary><b>💰 Bill of Materials — ₹1,480 INR Total</b></summary>

| Component | Cost |
| :--- | :---: |
| **ESP32-S CAM + OV2640/OV5640/GC2145** | ₹646 |
| *(OV2640 `1600×1200` / GC2145 `800×600` auto-tuned)* | — |
| **ESP32-CAM-MB USB Shield** | ₹92 |
| **ESP32 DevKit V1 Controller** | ₹350 |
| **SSD1306 0.96" OLED (128×64)** | ₹150 |
| **DHT11 Canopy Probe** | ₹57 |
| **8GB MicroSD (FAT32)** | ₹175 |
| **Pushbutton + Wiring** | ₹10 |
| **TOTAL HARDWARE** | **₹1,480** |

</details>

<details>
<summary><b>🔌 Controller Wand GPIO Pinout</b></summary>

| Module | ESP32 Pin | Protocol |
| :--- | :---: | :--- |
| **OLED Display** | `GPIO 21 / 22` | I2C (`0x3C`) |
| **DHT11 Sensor** | `GPIO 18` | 1-Wire |
| **Trigger Button** | `GPIO 27` $\to$ `GND` | `INPUT_PULLUP` |

</details>

<details>
<summary><b>🚀 1-Click Flash, Run & Test</b></summary>

> **Note:** Compile firmware in Arduino IDE first (or download precompiled binaries from Releases) before running the `.bat` flashers.

```bat
:: 1. Flash ESP32-CAM & Controller (Windows)
.\Flash_ESP32_CAM.bat COM7
.\Flash_ESP32_Controller.bat COM5

:: 2. Run Full Automated Verification Suite
.\Run_Tests.bat
```

**On Phone (100% Offline):**
1. Connect to Wi-Fi **`KRISHI-DRISHTI`** (`12345678`).
2. Open **`http://192.168.4.1/`** in Chrome/Safari.
3. Tap **`START AI SERVER`** & press **`[SCAN]`** on wand.

**Command-Line Tests:**
```bash
pip install -r requirements.txt
python tests/run_all_tests.py
```

</details>

<details>
<summary><b>📂 Repository Structure</b></summary>

* `firmware/` — ESP32-CAM + Controller `.ino` & `MicroclimateTracker` C++
* `ai_engine/` — `krishi_drishti_model.tflite`, `krishi_ai_daemon.py`, `krishi_ai_server.html`, `labels.json`
* `tests/` — 13 Python unit/integration tests, 60-specimen benchmark, C++ `-Werror` harness
* `docs/` — Architecture, wiring schematics, demonstration protocol
* `.github/workflows/ci.yml` — Automated C++ & Python verification

</details>

<div align="center">
  <img src="https://user-images.githubusercontent.com/73097560/115834477-dbab4500-a447-11eb-908a-139a6edaec5c.gif" width="100%" alt="Animated Divider"/>
</div>

## 🏆 Live Repository Card & Team

<div align="center">

<a href="https://github.com/gautamkr0104/KRISHI-DRISHTI">
  <img src="./assets/repo_card.svg" alt="KRISHI-DRISHTI Repo Card"/>
</a>

<br/><br/>

**Gautam Kumar & Abhinav Kumar** · [`LICENSE`](LICENSE)

<!-- ANIMATED WAVING FOOTER -->
<img src="https://capsule-render.vercel.app/api?type=waving&color=0:04120B,45:0D4A2E,100:00E676&height=105&section=footer&animation=fadeIn" width="100%" alt="Animated Footer"/>

</div>
