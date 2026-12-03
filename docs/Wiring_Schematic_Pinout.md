# KRISHI-DRISHTI: Complete Wiring Schematics & Pinout Guide

## 1. Controller Wand (ESP32 DevKit V1)

| Peripheral | DevKit V1 Pin | Function / Notes |
| :--- | :--- | :--- |
| **SSD1306 OLED SDA** | **GPIO 21** | I2C Data Line (Address `0x3C`) |
| **SSD1306 OLED SCL** | **GPIO 22** | I2C Clock Line |
| **SSD1306 OLED VCC** | **3V3** or **VIN** | Power Supply (3.3V or 5V from USB) |
| **SSD1306 OLED GND** | **GND** | Ground |
| **[MULTIFUNCTION] Pushbutton** | **GPIO 27** | Terminal 1 to GPIO 27, Terminal 2 to GND (`INPUT_PULLUP`). Unified 1-Button UI across **5 OLED Pages**: Short tap = Next screen (or Scan on Home); Long hold (>=800ms) = Trigger Scan from anywhere. |
| **DHT11 Data Pin** | **GPIO 18** | Digital Telemetry Pin (with 10k pull-up or 3-pin module) |
| **DHT11 VCC & GND** | **3V3 & GND** | Sensor Power |

---

## 2. Camera Unit (AI-Thinker ESP32-CAM + OV2640 / OV5640)

When using the **ESP32-CAM-MB Programmer Shield**, no manual jumper wires are required for programming or power. The camera snaps directly onto the shield headers.

> **Supported Camera Sensors:** Auto-detects **OV2640** (2MP, tuned to `UXGA 1600x1200` with `LENC/AEC2`), **OV5640** (5MP), or **GC2145** (`KRISHI_DRISHTI_Camera.ino` v2.5.1).  
> **XCLK Frequency:** **16 MHz** (deliberately below 20 MHz to eliminate DMA frame-buffer overflow / `FB-OVF`).

| Subsystem | Pin on ESP-32S | Hardware Assignment |
| :--- | :--- | :--- |
| **OV2640 / OV5640 / GC2145 D0 - D7** | GPIO 5, 18, 19, 21, 36, 39, 34, 35 | 8-bit DVP Parallel Video Bus (`Y2–Y9`) |
| **Camera PCLK / XCLK** | GPIO 22, GPIO 0 | Pixel Clock & External Master Clock (`16 MHz`) |
| **Camera VSYNC / HREF** | GPIO 25, GPIO 23 | Vertical Sync & Horizontal Reference |
| **Camera I2C (SIOC / SIOD)** | GPIO 27, GPIO 26 | Sensor Configuration SCCB Bus |
| **Camera Power Down (PWDN)** | GPIO 32 | Hardware sleep control (`RESET = -1`) |
| **MicroSD Slot** | GPIO 14 (CLK), GPIO 15 (CMD), GPIO 2 (DAT0) | 1-bit high-speed `SD_MMC` Mode (FAT32, 8GB) |
| **High-Power Flash LED** | **GPIO 4** | Transistor-driven ultra-bright white LED |
| **Power Input** | **5V & GND** | Regulated USB 5V via AMS1117-3.3 (`470uF` rail cap) |

---

## 3. Standardized Hardware BOM (₹1,480 INR)

| Component | Unit Cost (INR) |
| :--- | :---: |
| **ESP32-S CAM + OV2640/OV5640** | ₹646 |
| **ESP32-CAM-MB USB Shield** | ₹92 |
| **ESP32 DevKit V1 Controller** | ₹350 |
| **SSD1306 0.96" OLED (128×64, 5-Page UI)** | ₹150 |
| **DHT11 Canopy Probe (GPIO 18)** | ₹57 |
| **8GB MicroSD (FAT32)** | ₹175 |
| **Pushbutton (GPIO 27) + Wiring / 470uF Cap** | ₹10 |
| **TOTAL** | **₹1,480** |
