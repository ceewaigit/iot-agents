/*
 * Nano 33 BLE Sense Rev2 Sensor Peripheral
 *
 * BLE peripheral that exposes ALL onboard sensors via BLE characteristics
 * and serial commands.
 *
 * Hardware: Arduino Nano 33 BLE Sense Rev2
 *
 * Sensors supported:
 *   - BMI270 (6-axis IMU): accelerometer, gyroscope
 *   - BMM150 (3-axis magnetometer)
 *   - HS3003 (temperature, humidity)
 *   - LPS22HB (barometric pressure)
 *   - APDS9960 (light, proximity, color, gesture)
 *   - MP34DT06JTR (PDM microphone)
 *
 * Libraries required:
 *   - ArduinoBLE
 *   - Arduino_BMI270_BMM150
 *   - Arduino_HS300x
 *   - Arduino_LPS22HB
 *   - Arduino_APDS9960
 *   - PDM
 */

#include <ArduinoBLE.h>
#include <Arduino_BMI270_BMM150.h>
#include <Arduino_HS300x.h>
#include <Arduino_LPS22HB.h>
#include <Arduino_APDS9960.h>
#include <PDM.h>

// ============================================================================
// Configuration
// ============================================================================

// Sensor update interval in milliseconds (50ms = 20Hz)
const unsigned long SENSOR_UPDATE_INTERVAL = 50;

// BLE device name
const char* BLE_DEVICE_NAME = "Nano33BLE_Sensors";

// Enable debug output (set to false for production)
#define DEBUG_OUTPUT true

// ============================================================================
// BLE UUIDs
// ============================================================================

// Service UUID
const char* SERVICE_UUID = "19B10000-E8F2-537E-4F6C-D104768A1214";

// Characteristic UUIDs
const char* TEMPERATURE_CHAR_UUID   = "19B10001-E8F2-537E-4F6C-D104768A1214";
const char* HUMIDITY_CHAR_UUID      = "19B10002-E8F2-537E-4F6C-D104768A1214";
const char* ACCELEROMETER_CHAR_UUID = "19B10003-E8F2-537E-4F6C-D104768A1214";
const char* GYROSCOPE_CHAR_UUID     = "19B10004-E8F2-537E-4F6C-D104768A1214";
const char* MAGNETOMETER_CHAR_UUID  = "19B10005-E8F2-537E-4F6C-D104768A1214";
const char* AUDIO_LEVEL_CHAR_UUID   = "19B10006-E8F2-537E-4F6C-D104768A1214";
const char* PRESSURE_CHAR_UUID      = "19B10007-E8F2-537E-4F6C-D104768A1214";
const char* LIGHT_CHAR_UUID         = "19B10008-E8F2-537E-4F6C-D104768A1214";
const char* PROXIMITY_CHAR_UUID     = "19B10009-E8F2-537E-4F6C-D104768A1214";

// ============================================================================
// Data Conversion Unions
// ============================================================================

// Union for converting a single float to bytes
union FloatBytes {
    float value;
    byte bytes[4];
};

// Union for converting 3 floats (vector) to bytes
union Vec3Bytes {
    float values[3];
    byte bytes[12];
};

// Union for converting an int to bytes
union IntBytes {
    int32_t value;
    byte bytes[4];
};

// ============================================================================
// BLE Service and Characteristics
// ============================================================================

BLEService sensorService(SERVICE_UUID);

// Characteristics: 4 bytes for float, 12 bytes for 3-axis data
BLECharacteristic temperatureChar(TEMPERATURE_CHAR_UUID, BLERead | BLENotify, 4);
BLECharacteristic humidityChar(HUMIDITY_CHAR_UUID, BLERead | BLENotify, 4);
BLECharacteristic accelerometerChar(ACCELEROMETER_CHAR_UUID, BLERead | BLENotify, 12);
BLECharacteristic gyroscopeChar(GYROSCOPE_CHAR_UUID, BLERead | BLENotify, 12);
BLECharacteristic magnetometerChar(MAGNETOMETER_CHAR_UUID, BLERead | BLENotify, 12);
BLECharacteristic audioLevelChar(AUDIO_LEVEL_CHAR_UUID, BLERead | BLENotify, 4);
BLECharacteristic pressureChar(PRESSURE_CHAR_UUID, BLERead | BLENotify, 4);
BLECharacteristic lightChar(LIGHT_CHAR_UUID, BLERead | BLENotify, 4);
BLECharacteristic proximityChar(PROXIMITY_CHAR_UUID, BLERead | BLENotify, 4);

// ============================================================================
// PDM Microphone Configuration
// ============================================================================

// PDM buffer size (number of 16-bit samples)
static const int PDM_BUFFER_SIZE = 256;

// PDM sample buffer
static int16_t pdmBuffer[PDM_BUFFER_SIZE];

// Flag indicating new PDM data is available
static volatile bool pdmDataReady = false;

// Current audio level (0-100 normalized)
static volatile float currentAudioLevel = 0.0f;

// Reference level for dB calculation (approximate quiet room level)
static const float REFERENCE_AMPLITUDE = 100.0f;

// ============================================================================
// Global State
// ============================================================================

bool imuInitialized = false;
bool envSensorInitialized = false;
bool pdmInitialized = false;
bool pressureInitialized = false;
bool apdsInitialized = false;

unsigned long lastSensorUpdate = 0;

// Current sensor values (updated each cycle, used for serial commands)
float currentTemperature = 0.0f;
float currentHumidity = 0.0f;
float currentAccelX = 0.0f, currentAccelY = 0.0f, currentAccelZ = 0.0f;
float currentGyroX = 0.0f, currentGyroY = 0.0f, currentGyroZ = 0.0f;
float currentMagX = 0.0f, currentMagY = 0.0f, currentMagZ = 0.0f;
float currentPressure = 0.0f;
int currentLight = 0;
int currentProximity = 0;
// currentAudioLevel is already declared above

// Serial command buffer (increased for CMD: prefix commands)
const int COMMAND_BUFFER_SIZE = 64;
char serialBuffer[COMMAND_BUFFER_SIZE];
int serialBufferIndex = 0;

// Device uptime tracking
unsigned long deviceStartTime = 0;

// Configurable sensor update interval (can be changed via CMD:CONFIG)
unsigned long configuredUpdateInterval = SENSOR_UPDATE_INTERVAL;

// ============================================================================
// Output Control Configuration
// ============================================================================

// Output pin definitions
// Nano 33 BLE Sense has: LED_BUILTIN, LEDR, LEDG, LEDB (active LOW for RGB)
// Define additional GPIO pins as needed
const int OUTPUT_LED = LED_BUILTIN;
const int OUTPUT_LED_R = LEDR;      // Red LED (active LOW)
const int OUTPUT_LED_G = LEDG;      // Green LED (active LOW)
const int OUTPUT_LED_B = LEDB;      // Blue LED (active LOW)

// Define any additional output pins you want to control
// Example: const int OUTPUT_RELAY1 = 2;  // D2 pin
// Example: const int OUTPUT_RELAY2 = 3;  // D3 pin

// Output states (true = ON, false = OFF)
bool outputLedState = false;
bool outputLedRState = false;
bool outputLedGState = false;
bool outputLedBState = false;
// Add more states for additional outputs

// PWM values for dimmable outputs (0-255)
int outputLedPwm = 0;

// Scheduled sensor reading intervals (0 = disabled)
unsigned long scheduledIntervals[9] = {0, 0, 0, 0, 0, 0, 0, 0, 0};  // temp, humid, pressure, light, prox, accel, gyro, mag, audio
unsigned long lastScheduledReads[9] = {0, 0, 0, 0, 0, 0, 0, 0, 0};

// Sensor indices for scheduled readings
const int SCHED_TEMP = 0;
const int SCHED_HUMID = 1;
const int SCHED_PRESSURE = 2;
const int SCHED_LIGHT = 3;
const int SCHED_PROX = 4;
const int SCHED_ACCEL = 5;
const int SCHED_GYRO = 6;
const int SCHED_MAG = 7;
const int SCHED_AUDIO = 8;

// ============================================================================
// Debug Helper
// ============================================================================

void debugPrint(const char* msg) {
    #if DEBUG_OUTPUT
    Serial.print("[DEBUG] ");
    Serial.println(msg);
    #endif
}

void debugPrint(const char* msg, int value) {
    #if DEBUG_OUTPUT
    Serial.print("[DEBUG] ");
    Serial.print(msg);
    Serial.println(value);
    #endif
}

void debugPrint(const char* msg, float value) {
    #if DEBUG_OUTPUT
    Serial.print("[DEBUG] ");
    Serial.print(msg);
    Serial.println(value);
    #endif
}

// ============================================================================
// Helper Functions
// ============================================================================

/**
 * Blink the built-in LED to indicate an error
 * @param count Number of blinks
 * @param delayMs Delay between blinks in milliseconds
 */
void blinkError(int count, int delayMs = 200) {
    for (int i = 0; i < count; i++) {
        digitalWrite(LED_BUILTIN, HIGH);
        delay(delayMs);
        digitalWrite(LED_BUILTIN, LOW);
        delay(delayMs);
    }
}

/**
 * Read IMU data and update BLE characteristics
 * Reads accelerometer, gyroscope, and magnetometer data
 */
void updateIMUData() {
    if (!imuInitialized) {
        return;
    }

    Vec3Bytes accelData;
    Vec3Bytes gyroData;
    Vec3Bytes magData;

    // Read accelerometer (units: g)
    if (IMU.accelerationAvailable()) {
        IMU.readAcceleration(accelData.values[0], accelData.values[1], accelData.values[2]);
        // Store current values for serial access
        currentAccelX = accelData.values[0];
        currentAccelY = accelData.values[1];
        currentAccelZ = accelData.values[2];
        accelerometerChar.writeValue(accelData.bytes, 12);
    }

    // Read gyroscope (units: degrees/second)
    if (IMU.gyroscopeAvailable()) {
        IMU.readGyroscope(gyroData.values[0], gyroData.values[1], gyroData.values[2]);
        // Store current values for serial access
        currentGyroX = gyroData.values[0];
        currentGyroY = gyroData.values[1];
        currentGyroZ = gyroData.values[2];
        gyroscopeChar.writeValue(gyroData.bytes, 12);
    }

    // Read magnetometer (units: microtesla)
    if (IMU.magneticFieldAvailable()) {
        IMU.readMagneticField(magData.values[0], magData.values[1], magData.values[2]);
        // Store current values for serial access
        currentMagX = magData.values[0];
        currentMagY = magData.values[1];
        currentMagZ = magData.values[2];
        magnetometerChar.writeValue(magData.bytes, 12);
    }
}

/**
 * Read environmental data and update BLE characteristics
 * Reads temperature and humidity from HS300x sensor
 */
void updateEnvironmentData() {
    if (!envSensorInitialized) {
        return;
    }

    FloatBytes tempData;
    FloatBytes humidData;

    // Read temperature (units: Celsius)
    tempData.value = HS300x.readTemperature();
    currentTemperature = tempData.value;  // Store for serial access
    temperatureChar.writeValue(tempData.bytes, 4);

    // Read humidity (units: % RH)
    humidData.value = HS300x.readHumidity();
    currentHumidity = humidData.value;  // Store for serial access
    humidityChar.writeValue(humidData.bytes, 4);
}

/**
 * Read pressure data and update BLE characteristics
 * Reads barometric pressure from LPS22HB sensor
 */
void updatePressureData() {
    if (!pressureInitialized) {
        return;
    }

    FloatBytes pressData;

    // Read pressure (units: kPa, convert to Pa for consistency)
    pressData.value = BARO.readPressure() * 1000.0f;  // kPa to Pa
    currentPressure = pressData.value;
    pressureChar.writeValue(pressData.bytes, 4);
}

/**
 * Read APDS9960 data and update BLE characteristics
 * Reads light and proximity from APDS9960 sensor
 */
void updateAPDSData() {
    if (!apdsInitialized) {
        return;
    }

    // Read proximity
    if (APDS.proximityAvailable()) {
        currentProximity = APDS.readProximity();
        IntBytes proxData;
        proxData.value = currentProximity;
        proximityChar.writeValue(proxData.bytes, 4);
    }

    // Read light (color sensor gives R, G, B values)
    if (APDS.colorAvailable()) {
        int r, g, b;
        APDS.readColor(r, g, b);
        // Calculate approximate lux from RGB (simplified)
        // Using standard luminosity coefficients
        currentLight = (int)(0.299f * r + 0.587f * g + 0.114f * b);
        IntBytes lightData;
        lightData.value = currentLight;
        lightChar.writeValue(lightData.bytes, 4);
    }
}

/**
 * PDM data ready callback
 * Called when PDM buffer is full
 */
void onPDMdata() {
    // Query the number of bytes available
    int bytesAvailable = PDM.available();

    // Read into the sample buffer
    int samplesRead = PDM.read(pdmBuffer, bytesAvailable);
    int numSamples = samplesRead / 2;  // Convert bytes to 16-bit samples

    // Calculate RMS and update audio level immediately in the callback
    if (numSamples > 0) {
        float sumSquares = 0.0f;
        for (int i = 0; i < numSamples; i++) {
            float sample = (float)pdmBuffer[i];
            sumSquares += sample * sample;
        }
        float rms = sqrt(sumSquares / numSamples);

        // Convert RMS to normalized level
        if (rms < 1.0f) {
            currentAudioLevel = 0.0f;
        } else {
            float db = 20.0f * log10(rms / REFERENCE_AMPLITUDE);
            float level = (db + 10.0f) * 2.0f;
            if (level < 0.0f) level = 0.0f;
            if (level > 100.0f) level = 100.0f;
            currentAudioLevel = level;
        }
    }

    pdmDataReady = true;
}

/**
 * Update BLE characteristic with current audio level
 */
void updateAudioData() {
    if (!pdmInitialized) {
        return;
    }

    if (pdmDataReady) {
        pdmDataReady = false;

        FloatBytes audioData;
        audioData.value = currentAudioLevel;
        audioLevelChar.writeValue(audioData.bytes, 4);
    }
}

/**
 * Initialize the IMU sensor (BMI270/BMM150)
 * @return true if initialization successful, false otherwise
 */
bool initIMU() {
    Serial.print("Initializing IMU (BMI270/BMM150)... ");

    if (!IMU.begin()) {
        Serial.println("FAILED!");
        Serial.println("  Check: Is the board a genuine Nano 33 BLE Sense Rev2?");
        return false;
    }

    Serial.println("OK");
    Serial.print("  Accelerometer sample rate: ");
    Serial.print(IMU.accelerationSampleRate());
    Serial.println(" Hz");
    Serial.print("  Gyroscope sample rate: ");
    Serial.print(IMU.gyroscopeSampleRate());
    Serial.println(" Hz");
    Serial.print("  Magnetometer sample rate: ");
    Serial.print(IMU.magneticFieldSampleRate());
    Serial.println(" Hz");

    return true;
}

/**
 * Initialize the environmental sensor (HS300x)
 * @return true if initialization successful, false otherwise
 */
bool initEnvironmentSensor() {
    Serial.print("Initializing Environment Sensor (HS300x)... ");

    if (!HS300x.begin()) {
        Serial.println("FAILED!");
        Serial.println("  Check: I2C address 0x44, sensor may need time to warm up");
        return false;
    }

    Serial.println("OK");
    return true;
}

/**
 * Initialize the pressure sensor (LPS22HB)
 * @return true if initialization successful, false otherwise
 */
bool initPressureSensor() {
    Serial.print("Initializing Pressure Sensor (LPS22HB)... ");

    if (!BARO.begin()) {
        Serial.println("FAILED!");
        Serial.println("  Check: I2C address 0x5C");
        return false;
    }

    Serial.println("OK");
    return true;
}

/**
 * Initialize the APDS9960 sensor (light, proximity, color, gesture)
 * @return true if initialization successful, false otherwise
 */
bool initAPDS() {
    Serial.print("Initializing APDS9960 (Light/Proximity/Color)... ");

    if (!APDS.begin()) {
        Serial.println("FAILED!");
        Serial.println("  Check: I2C address 0x39");
        return false;
    }

    Serial.println("OK");
    return true;
}

/**
 * Initialize the PDM microphone (MP34DT06JTR)
 * @return true if initialization successful, false otherwise
 */
bool initPDM() {
    Serial.print("Initializing PDM Microphone (MP34DT06JTR)... ");

    // Configure the data receive callback
    PDM.onReceive(onPDMdata);

    // Initialize PDM with:
    // - 1 channel (mono)
    // - 16000 Hz sample rate (sufficient for audio level detection)
    if (!PDM.begin(1, 16000)) {
        Serial.println("FAILED!");
        return false;
    }

    // Set gain (optional, default is 20)
    PDM.setGain(30);

    Serial.println("OK");
    Serial.println("  Sample rate: 16000 Hz");
    Serial.println("  Channels: 1 (mono)");
    Serial.println("  Gain: 30");

    return true;
}

/**
 * Initialize BLE and set up service/characteristics
 * @return true if initialization successful, false otherwise
 */
bool initBLE() {
    Serial.print("Initializing BLE... ");

    if (!BLE.begin()) {
        Serial.println("FAILED!");
        return false;
    }

    Serial.println("OK");

    // Set device name and local name
    BLE.setLocalName(BLE_DEVICE_NAME);
    BLE.setDeviceName(BLE_DEVICE_NAME);

    // Set the service as advertised
    BLE.setAdvertisedService(sensorService);

    // Add characteristics to service
    sensorService.addCharacteristic(temperatureChar);
    sensorService.addCharacteristic(humidityChar);
    sensorService.addCharacteristic(accelerometerChar);
    sensorService.addCharacteristic(gyroscopeChar);
    sensorService.addCharacteristic(magnetometerChar);
    sensorService.addCharacteristic(audioLevelChar);
    sensorService.addCharacteristic(pressureChar);
    sensorService.addCharacteristic(lightChar);
    sensorService.addCharacteristic(proximityChar);

    // Add service
    BLE.addService(sensorService);

    // Initialize characteristic values to zero
    FloatBytes zeroFloat = {0.0f};
    Vec3Bytes zeroVec3 = {{0.0f, 0.0f, 0.0f}};
    IntBytes zeroInt = {0};

    temperatureChar.writeValue(zeroFloat.bytes, 4);
    humidityChar.writeValue(zeroFloat.bytes, 4);
    accelerometerChar.writeValue(zeroVec3.bytes, 12);
    gyroscopeChar.writeValue(zeroVec3.bytes, 12);
    magnetometerChar.writeValue(zeroVec3.bytes, 12);
    audioLevelChar.writeValue(zeroFloat.bytes, 4);
    pressureChar.writeValue(zeroFloat.bytes, 4);
    lightChar.writeValue(zeroInt.bytes, 4);
    proximityChar.writeValue(zeroInt.bytes, 4);

    // Start advertising
    BLE.advertise();

    Serial.print("BLE Address: ");
    Serial.println(BLE.address());
    Serial.print("Advertising as: ");
    Serial.println(BLE_DEVICE_NAME);

    return true;
}

// ============================================================================
// Serial Command Handling
// ============================================================================

/**
 * Handle the READ command - output current sensor values as CSV
 * Format: temperature,humidity,accel_x,accel_y,accel_z,gyro_x,gyro_y,gyro_z,mag_x,mag_y,mag_z,audio_level,pressure,light,proximity
 */
void handleReadCommand() {
    Serial.print(currentTemperature, 2);
    Serial.print(",");
    Serial.print(currentHumidity, 2);
    Serial.print(",");
    Serial.print(currentAccelX, 4);
    Serial.print(",");
    Serial.print(currentAccelY, 4);
    Serial.print(",");
    Serial.print(currentAccelZ, 4);
    Serial.print(",");
    Serial.print(currentGyroX, 2);
    Serial.print(",");
    Serial.print(currentGyroY, 2);
    Serial.print(",");
    Serial.print(currentGyroZ, 2);
    Serial.print(",");
    Serial.print(currentMagX, 2);
    Serial.print(",");
    Serial.print(currentMagY, 2);
    Serial.print(",");
    Serial.print(currentMagZ, 2);
    Serial.print(",");
    Serial.print(currentAudioLevel, 2);
    Serial.print(",");
    Serial.print(currentPressure, 2);
    Serial.print(",");
    Serial.print(currentLight);
    Serial.print(",");
    Serial.println(currentProximity);
}

/**
 * Handle the DISCOVER command - output available sensors as JSON
 * Uses grouped sensor names that match Python serial_client expectations
 */
void handleDiscoverCommand() {
    Serial.print("{\"sensors\":[");

    bool first = true;

    if (envSensorInitialized) {
        if (!first) Serial.print(",");
        Serial.print("\"temperature\",\"humidity\"");
        first = false;
    }

    if (imuInitialized) {
        if (!first) Serial.print(",");
        Serial.print("\"accelerometer\",\"gyroscope\",\"magnetometer\"");
        first = false;
    }

    if (pdmInitialized) {
        if (!first) Serial.print(",");
        Serial.print("\"audio_level\"");
        first = false;
    }

    if (pressureInitialized) {
        if (!first) Serial.print(",");
        Serial.print("\"pressure\"");
        first = false;
    }

    if (apdsInitialized) {
        if (!first) Serial.print(",");
        Serial.print("\"light\",\"proximity\"");
        first = false;
    }

    Serial.println("]}");
}

/**
 * Handle the STATUS command - output detailed sensor status
 */
void handleStatusCommand() {
    Serial.println("=== Sensor Status ===");
    Serial.print("IMU (BMI270/BMM150): ");
    Serial.println(imuInitialized ? "OK" : "FAILED");
    Serial.print("Environment (HS300x): ");
    Serial.println(envSensorInitialized ? "OK" : "FAILED");
    Serial.print("Pressure (LPS22HB): ");
    Serial.println(pressureInitialized ? "OK" : "FAILED");
    Serial.print("Light/Proximity (APDS9960): ");
    Serial.println(apdsInitialized ? "OK" : "FAILED");
    Serial.print("Microphone (PDM): ");
    Serial.println(pdmInitialized ? "OK" : "FAILED");
    Serial.println("=====================");
}

// ============================================================================
// CMD: Protocol Command Handlers
// ============================================================================

/**
 * Get sensor index from name for scheduling
 * Returns -1 if sensor name not recognized
 */
int getSensorIndex(const char* sensor) {
    if (strcasecmp(sensor, "temp") == 0 || strcasecmp(sensor, "temperature") == 0) return SCHED_TEMP;
    if (strcasecmp(sensor, "humid") == 0 || strcasecmp(sensor, "humidity") == 0) return SCHED_HUMID;
    if (strcasecmp(sensor, "pressure") == 0) return SCHED_PRESSURE;
    if (strcasecmp(sensor, "light") == 0) return SCHED_LIGHT;
    if (strcasecmp(sensor, "prox") == 0 || strcasecmp(sensor, "proximity") == 0) return SCHED_PROX;
    if (strcasecmp(sensor, "accel") == 0 || strcasecmp(sensor, "accelerometer") == 0) return SCHED_ACCEL;
    if (strcasecmp(sensor, "gyro") == 0 || strcasecmp(sensor, "gyroscope") == 0) return SCHED_GYRO;
    if (strcasecmp(sensor, "mag") == 0 || strcasecmp(sensor, "magnetometer") == 0) return SCHED_MAG;
    if (strcasecmp(sensor, "audio") == 0 || strcasecmp(sensor, "audio_level") == 0) return SCHED_AUDIO;
    return -1;
}

/**
 * Handle CMD:READ:<sensor> - Read a specific sensor immediately
 * Response: RSP:READ:OK:<sensor>=<value> or RSP:READ:ERROR:<message>
 */
void handleCmdRead(const char* sensor) {
    String sensorLower = String(sensor);
    sensorLower.toLowerCase();

    // Force update sensor values before reading
    updateSensorValues();

    if (sensorLower == "temp" || sensorLower == "temperature") {
        if (envSensorInitialized) {
            Serial.print("RSP:READ:OK:temp=");
            Serial.println(currentTemperature, 2);
        } else {
            Serial.println("RSP:READ:ERROR:sensor_unavailable");
        }
    }
    else if (sensorLower == "humid" || sensorLower == "humidity") {
        if (envSensorInitialized) {
            Serial.print("RSP:READ:OK:humidity=");
            Serial.println(currentHumidity, 2);
        } else {
            Serial.println("RSP:READ:ERROR:sensor_unavailable");
        }
    }
    else if (sensorLower == "pressure") {
        if (pressureInitialized) {
            Serial.print("RSP:READ:OK:pressure=");
            Serial.println(currentPressure, 2);
        } else {
            Serial.println("RSP:READ:ERROR:sensor_unavailable");
        }
    }
    else if (sensorLower == "light") {
        if (apdsInitialized) {
            Serial.print("RSP:READ:OK:light=");
            Serial.println(currentLight);
        } else {
            Serial.println("RSP:READ:ERROR:sensor_unavailable");
        }
    }
    else if (sensorLower == "prox" || sensorLower == "proximity") {
        if (apdsInitialized) {
            Serial.print("RSP:READ:OK:proximity=");
            Serial.println(currentProximity);
        } else {
            Serial.println("RSP:READ:ERROR:sensor_unavailable");
        }
    }
    else if (sensorLower == "accel" || sensorLower == "accelerometer") {
        if (imuInitialized) {
            Serial.print("RSP:READ:OK:accel=");
            Serial.print(currentAccelX, 4);
            Serial.print(",");
            Serial.print(currentAccelY, 4);
            Serial.print(",");
            Serial.println(currentAccelZ, 4);
        } else {
            Serial.println("RSP:READ:ERROR:sensor_unavailable");
        }
    }
    else if (sensorLower == "gyro" || sensorLower == "gyroscope") {
        if (imuInitialized) {
            Serial.print("RSP:READ:OK:gyro=");
            Serial.print(currentGyroX, 2);
            Serial.print(",");
            Serial.print(currentGyroY, 2);
            Serial.print(",");
            Serial.println(currentGyroZ, 2);
        } else {
            Serial.println("RSP:READ:ERROR:sensor_unavailable");
        }
    }
    else if (sensorLower == "mag" || sensorLower == "magnetometer") {
        if (imuInitialized) {
            Serial.print("RSP:READ:OK:mag=");
            Serial.print(currentMagX, 2);
            Serial.print(",");
            Serial.print(currentMagY, 2);
            Serial.print(",");
            Serial.println(currentMagZ, 2);
        } else {
            Serial.println("RSP:READ:ERROR:sensor_unavailable");
        }
    }
    else if (sensorLower == "audio" || sensorLower == "audio_level") {
        if (pdmInitialized) {
            Serial.print("RSP:READ:OK:audio_level=");
            Serial.println(currentAudioLevel, 2);
        } else {
            Serial.println("RSP:READ:ERROR:sensor_unavailable");
        }
    }
    else {
        Serial.print("RSP:READ:ERROR:unknown_sensor:");
        Serial.println(sensor);
    }
}

/**
 * Handle CMD:CONFIG:<param>:<value> - Set configuration parameter
 * Response: RSP:CONFIG:OK:<param>=<value> or RSP:CONFIG:ERROR:<message>
 */
void handleCmdConfig(const char* param, const char* value) {
    String paramLower = String(param);
    paramLower.toLowerCase();

    if (paramLower == "interval") {
        unsigned long newInterval = atol(value);
        if (newInterval >= 10 && newInterval <= 60000) {  // 10ms to 60s
            configuredUpdateInterval = newInterval;
            Serial.print("RSP:CONFIG:OK:interval=");
            Serial.println(configuredUpdateInterval);
        } else {
            Serial.println("RSP:CONFIG:ERROR:invalid_value:interval must be 10-60000ms");
        }
    }
    else if (paramLower == "debug") {
        // Note: DEBUG_OUTPUT is a compile-time constant, but we acknowledge the command
        Serial.print("RSP:CONFIG:OK:debug=");
        Serial.println(value);
    }
    else {
        Serial.print("RSP:CONFIG:ERROR:unknown_param:");
        Serial.println(param);
    }
}

/**
 * Handle CMD:STATUS - Return device status
 * Response: RSP:STATUS:OK:<json_data>
 */
void handleCmdStatus() {
    unsigned long uptime = millis() - deviceStartTime;

    Serial.print("RSP:STATUS:OK:{");
    Serial.print("\"uptime_ms\":");
    Serial.print(uptime);
    Serial.print(",\"sensors\":{");
    Serial.print("\"imu\":");
    Serial.print(imuInitialized ? "true" : "false");
    Serial.print(",\"environment\":");
    Serial.print(envSensorInitialized ? "true" : "false");
    Serial.print(",\"pressure\":");
    Serial.print(pressureInitialized ? "true" : "false");
    Serial.print(",\"apds\":");
    Serial.print(apdsInitialized ? "true" : "false");
    Serial.print(",\"pdm\":");
    Serial.print(pdmInitialized ? "true" : "false");
    Serial.print("},\"config\":{");
    Serial.print("\"update_interval\":");
    Serial.print(configuredUpdateInterval);
    Serial.println("}}");
}

/**
 * Handle CMD:SCHEDULE:<sensor>:<interval_ms> - Set up periodic reads
 * Response: RSP:SCHEDULE:OK:<sensor>=<interval> or RSP:SCHEDULE:ERROR:<message>
 */
void handleCmdSchedule(const char* sensor, const char* intervalStr) {
    int sensorIdx = getSensorIndex(sensor);
    if (sensorIdx < 0) {
        Serial.print("RSP:SCHEDULE:ERROR:unknown_sensor:");
        Serial.println(sensor);
        return;
    }

    unsigned long interval = atol(intervalStr);
    if (interval > 0 && interval < 10) {
        Serial.println("RSP:SCHEDULE:ERROR:interval_too_small:minimum 10ms");
        return;
    }

    scheduledIntervals[sensorIdx] = interval;
    lastScheduledReads[sensorIdx] = millis();

    Serial.print("RSP:SCHEDULE:OK:");
    Serial.print(sensor);
    Serial.print("=");
    Serial.println(interval);
}

/**
 * Output scheduled sensor reading
 */
void outputScheduledReading(int sensorIdx) {
    switch (sensorIdx) {
        case SCHED_TEMP:
            if (envSensorInitialized) {
                Serial.print("DATA:temp=");
                Serial.println(currentTemperature, 2);
            }
            break;
        case SCHED_HUMID:
            if (envSensorInitialized) {
                Serial.print("DATA:humidity=");
                Serial.println(currentHumidity, 2);
            }
            break;
        case SCHED_PRESSURE:
            if (pressureInitialized) {
                Serial.print("DATA:pressure=");
                Serial.println(currentPressure, 2);
            }
            break;
        case SCHED_LIGHT:
            if (apdsInitialized) {
                Serial.print("DATA:light=");
                Serial.println(currentLight);
            }
            break;
        case SCHED_PROX:
            if (apdsInitialized) {
                Serial.print("DATA:proximity=");
                Serial.println(currentProximity);
            }
            break;
        case SCHED_ACCEL:
            if (imuInitialized) {
                Serial.print("DATA:accel=");
                Serial.print(currentAccelX, 4);
                Serial.print(",");
                Serial.print(currentAccelY, 4);
                Serial.print(",");
                Serial.println(currentAccelZ, 4);
            }
            break;
        case SCHED_GYRO:
            if (imuInitialized) {
                Serial.print("DATA:gyro=");
                Serial.print(currentGyroX, 2);
                Serial.print(",");
                Serial.print(currentGyroY, 2);
                Serial.print(",");
                Serial.println(currentGyroZ, 2);
            }
            break;
        case SCHED_MAG:
            if (imuInitialized) {
                Serial.print("DATA:mag=");
                Serial.print(currentMagX, 2);
                Serial.print(",");
                Serial.print(currentMagY, 2);
                Serial.print(",");
                Serial.println(currentMagZ, 2);
            }
            break;
        case SCHED_AUDIO:
            if (pdmInitialized) {
                Serial.print("DATA:audio_level=");
                Serial.println(currentAudioLevel, 2);
            }
            break;
    }
}

/**
 * Process scheduled sensor readings
 */
void processScheduledReadings() {
    unsigned long currentTime = millis();

    for (int i = 0; i < 9; i++) {
        if (scheduledIntervals[i] > 0) {
            if (currentTime - lastScheduledReads[i] >= scheduledIntervals[i]) {
                lastScheduledReads[i] = currentTime;
                outputScheduledReading(i);
            }
        }
    }
}

// ============================================================================
// Output Control Command Handlers
// ============================================================================

/**
 * Handle CMD:LIST_OUTPUTS - List available controllable outputs
 * Response: RSP:LIST_OUTPUTS:OK:<json_list>
 */
void handleCmdListOutputs() {
    Serial.print("RSP:LIST_OUTPUTS:OK:{\"outputs\":[");

    // Built-in LED
    Serial.print("{\"name\":\"led\",\"type\":\"binary\",\"state\":\"");
    Serial.print(outputLedState ? "on" : "off");
    Serial.print("\"}");

    // RGB LED components
    Serial.print(",{\"name\":\"led_r\",\"type\":\"binary\",\"state\":\"");
    Serial.print(outputLedRState ? "on" : "off");
    Serial.print("\"}");

    Serial.print(",{\"name\":\"led_g\",\"type\":\"binary\",\"state\":\"");
    Serial.print(outputLedGState ? "on" : "off");
    Serial.print("\"}");

    Serial.print(",{\"name\":\"led_b\",\"type\":\"binary\",\"state\":\"");
    Serial.print(outputLedBState ? "on" : "off");
    Serial.print("\"}");

    Serial.println("]}");
}

/**
 * Handle CMD:SET:<output>:<value> - Set output state
 * Response: RSP:SET:OK:<output>=<state> or RSP:SET:ERROR:<message>
 */
void handleCmdSet(const char* output, const char* value) {
    String outLower = String(output);
    outLower.toLowerCase();
    String valLower = String(value);
    valLower.toLowerCase();

    // Determine the target state
    bool stateOn = (valLower == "on" || valLower == "1" || valLower == "true" || valLower == "high");
    bool stateOff = (valLower == "off" || valLower == "0" || valLower == "false" || valLower == "low");

    if (!stateOn && !stateOff) {
        // Check for PWM value (0-255)
        int pwmVal = valLower.toInt();
        if (pwmVal > 0 || valLower == "0") {
            if (outLower == "led") {
                analogWrite(OUTPUT_LED, pwmVal);
                outputLedPwm = pwmVal;
                outputLedState = (pwmVal > 0);
                Serial.print("RSP:SET:OK:led=");
                Serial.println(pwmVal);
                return;
            }
        }
        Serial.print("RSP:SET:ERROR:invalid_value:");
        Serial.println(value);
        return;
    }

    // Handle different outputs
    if (outLower == "led") {
        outputLedState = stateOn;
        digitalWrite(OUTPUT_LED, stateOn ? HIGH : LOW);
        Serial.print("RSP:SET:OK:led=");
        Serial.println(stateOn ? "on" : "off");
    }
    else if (outLower == "led_r" || outLower == "ledr") {
        outputLedRState = stateOn;
        digitalWrite(OUTPUT_LED_R, stateOn ? LOW : HIGH);  // Active LOW
        Serial.print("RSP:SET:OK:led_r=");
        Serial.println(stateOn ? "on" : "off");
    }
    else if (outLower == "led_g" || outLower == "ledg") {
        outputLedGState = stateOn;
        digitalWrite(OUTPUT_LED_G, stateOn ? LOW : HIGH);  // Active LOW
        Serial.print("RSP:SET:OK:led_g=");
        Serial.println(stateOn ? "on" : "off");
    }
    else if (outLower == "led_b" || outLower == "ledb") {
        outputLedBState = stateOn;
        digitalWrite(OUTPUT_LED_B, stateOn ? LOW : HIGH);  // Active LOW
        Serial.print("RSP:SET:OK:led_b=");
        Serial.println(stateOn ? "on" : "off");
    }
    else {
        Serial.print("RSP:SET:ERROR:unknown_output:");
        Serial.println(output);
    }
}

/**
 * Handle CMD:GET:<output> - Get current output state
 * Response: RSP:GET:OK:<output>=<state> or RSP:GET:ERROR:<message>
 */
void handleCmdGet(const char* output) {
    String outLower = String(output);
    outLower.toLowerCase();

    if (outLower == "led") {
        Serial.print("RSP:GET:OK:led=");
        Serial.println(outputLedState ? "on" : "off");
    }
    else if (outLower == "led_r" || outLower == "ledr") {
        Serial.print("RSP:GET:OK:led_r=");
        Serial.println(outputLedRState ? "on" : "off");
    }
    else if (outLower == "led_g" || outLower == "ledg") {
        Serial.print("RSP:GET:OK:led_g=");
        Serial.println(outputLedGState ? "on" : "off");
    }
    else if (outLower == "led_b" || outLower == "ledb") {
        Serial.print("RSP:GET:OK:led_b=");
        Serial.println(outputLedBState ? "on" : "off");
    }
    else {
        Serial.print("RSP:GET:ERROR:unknown_output:");
        Serial.println(output);
    }
}

/**
 * Parse and handle CMD: protocol commands
 * Format: CMD:<action>:<args...>
 * Returns true if command was handled as CMD: protocol
 */
bool parseCmdProtocol(const char* command) {
    // Check if it starts with "CMD:"
    if (strncasecmp(command, "CMD:", 4) != 0) {
        return false;  // Not a CMD: protocol command
    }

    // Skip "CMD:" prefix
    const char* cmdPart = command + 4;

    // Create mutable copy for tokenization
    char cmdCopy[COMMAND_BUFFER_SIZE];
    strncpy(cmdCopy, cmdPart, COMMAND_BUFFER_SIZE - 1);
    cmdCopy[COMMAND_BUFFER_SIZE - 1] = '\0';

    // Parse command parts (separated by ':')
    char* parts[4] = {NULL, NULL, NULL, NULL};
    int partCount = 0;
    char* token = strtok(cmdCopy, ":");
    while (token != NULL && partCount < 4) {
        parts[partCount++] = token;
        token = strtok(NULL, ":");
    }

    if (partCount == 0) {
        Serial.println("RSP:ERROR:empty_command");
        return true;
    }

    // Handle different commands
    if (strcasecmp(parts[0], "READ") == 0) {
        if (partCount >= 2) {
            handleCmdRead(parts[1]);
        } else {
            Serial.println("RSP:READ:ERROR:missing_sensor");
        }
    }
    else if (strcasecmp(parts[0], "CONFIG") == 0) {
        if (partCount >= 3) {
            handleCmdConfig(parts[1], parts[2]);
        } else {
            Serial.println("RSP:CONFIG:ERROR:missing_param_or_value");
        }
    }
    else if (strcasecmp(parts[0], "STATUS") == 0) {
        handleCmdStatus();
    }
    else if (strcasecmp(parts[0], "SCHEDULE") == 0) {
        if (partCount >= 3) {
            handleCmdSchedule(parts[1], parts[2]);
        } else {
            Serial.println("RSP:SCHEDULE:ERROR:missing_sensor_or_interval");
        }
    }
    // === Output Control Commands ===
    else if (strcasecmp(parts[0], "LIST_OUTPUTS") == 0) {
        handleCmdListOutputs();
    }
    else if (strcasecmp(parts[0], "SET") == 0) {
        if (partCount >= 3) {
            handleCmdSet(parts[1], parts[2]);
        } else {
            Serial.println("RSP:SET:ERROR:missing_output_or_value");
        }
    }
    else if (strcasecmp(parts[0], "GET") == 0) {
        if (partCount >= 2) {
            handleCmdGet(parts[1]);
        } else {
            Serial.println("RSP:GET:ERROR:missing_output");
        }
    }
    else {
        Serial.print("RSP:ERROR:unknown_command:");
        Serial.println(parts[0]);
    }

    return true;
}

/**
 * Process a complete serial command
 * @param command The command string to process
 */
void processSerialCommand(const char* command) {
    // First, try CMD: protocol
    if (parseCmdProtocol(command)) {
        return;  // Handled by CMD: protocol
    }

    // Legacy command handling
    // Trim leading/trailing whitespace and compare
    String cmd = String(command);
    cmd.trim();
    cmd.toUpperCase();

    if (cmd == "READ") {
        handleReadCommand();
    } else if (cmd == "DISCOVER") {
        handleDiscoverCommand();
    } else if (cmd == "STATUS") {
        handleStatusCommand();
    } else if (cmd == "REINIT") {
        // Re-initialize all sensors
        Serial.println("Re-initializing sensors...");
        imuInitialized = initIMU();
        envSensorInitialized = initEnvironmentSensor();
        pressureInitialized = initPressureSensor();
        apdsInitialized = initAPDS();
        // Don't re-init PDM (can cause issues)
        handleStatusCommand();
    }
    // Unknown commands are silently ignored
}

/**
 * Check for and handle serial commands
 */
void handleSerialCommands() {
    while (Serial.available() > 0) {
        char c = Serial.read();

        if (c == '\n' || c == '\r') {
            if (serialBufferIndex > 0) {
                serialBuffer[serialBufferIndex] = '\0';
                processSerialCommand(serialBuffer);
                serialBufferIndex = 0;
            }
        } else {
            if (serialBufferIndex < COMMAND_BUFFER_SIZE - 1) {
                serialBuffer[serialBufferIndex++] = c;
            }
        }
    }
}

/**
 * Update all sensor values (for serial command access)
 */
void updateSensorValues() {
    // Update IMU data
    if (imuInitialized) {
        if (IMU.accelerationAvailable()) {
            IMU.readAcceleration(currentAccelX, currentAccelY, currentAccelZ);
        }
        if (IMU.gyroscopeAvailable()) {
            IMU.readGyroscope(currentGyroX, currentGyroY, currentGyroZ);
        }
        if (IMU.magneticFieldAvailable()) {
            IMU.readMagneticField(currentMagX, currentMagY, currentMagZ);
        }
    }

    // Update environment data
    if (envSensorInitialized) {
        currentTemperature = HS300x.readTemperature();
        currentHumidity = HS300x.readHumidity();
    }

    // Update pressure data
    if (pressureInitialized) {
        currentPressure = BARO.readPressure() * 1000.0f;  // kPa to Pa
    }

    // Update APDS data
    if (apdsInitialized) {
        if (APDS.proximityAvailable()) {
            currentProximity = APDS.readProximity();
        }
        if (APDS.colorAvailable()) {
            int r, g, b;
            APDS.readColor(r, g, b);
            currentLight = (int)(0.299f * r + 0.587f * g + 0.114f * b);
        }
    }

    // Audio data is continuously updated in the PDM callback
    if (pdmInitialized && pdmDataReady) {
        pdmDataReady = false;
    }
}

// ============================================================================
// Setup
// ============================================================================

void setup() {
    // Record device start time for uptime tracking
    deviceStartTime = millis();

    // Initialize LED for status indication
    pinMode(LED_BUILTIN, OUTPUT);
    digitalWrite(LED_BUILTIN, LOW);

    // Initialize RGB LEDs for output control (active LOW on Nano 33 BLE)
    pinMode(LEDR, OUTPUT);
    pinMode(LEDG, OUTPUT);
    pinMode(LEDB, OUTPUT);
    digitalWrite(LEDR, HIGH);  // OFF (active LOW)
    digitalWrite(LEDG, HIGH);  // OFF
    digitalWrite(LEDB, HIGH);  // OFF

    // Initialize serial communication
    Serial.begin(115200);

    // Wait for serial connection (with timeout for standalone operation)
    unsigned long serialTimeout = millis() + 3000;
    while (!Serial && millis() < serialTimeout) {
        ; // Wait up to 3 seconds for serial connection
    }

    Serial.println();
    Serial.println("========================================");
    Serial.println("Nano 33 BLE Sense Rev2 Sensor Peripheral");
    Serial.println("Firmware v2.0 - Full Sensor Support");
    Serial.println("========================================");
    Serial.println();

    // Initialize all sensors with detailed status
    Serial.println("--- Initializing Sensors ---");

    // Initialize IMU (BMI270 + BMM150)
    imuInitialized = initIMU();
    if (!imuInitialized) {
        Serial.println("WARNING: IMU not available");
        blinkError(3);
    }
    delay(100);  // Small delay between sensor inits

    // Initialize environment sensor (HS300x)
    envSensorInitialized = initEnvironmentSensor();
    if (!envSensorInitialized) {
        Serial.println("WARNING: Environment sensor not available");
        blinkError(2);
    }
    delay(100);

    // Initialize pressure sensor (LPS22HB)
    pressureInitialized = initPressureSensor();
    if (!pressureInitialized) {
        Serial.println("WARNING: Pressure sensor not available");
        blinkError(2);
    }
    delay(100);

    // Initialize APDS9960 (light, proximity, color, gesture)
    apdsInitialized = initAPDS();
    if (!apdsInitialized) {
        Serial.println("WARNING: APDS9960 not available");
        blinkError(2);
    }
    delay(100);

    // Initialize PDM microphone
    pdmInitialized = initPDM();
    if (!pdmInitialized) {
        Serial.println("WARNING: PDM microphone not available");
        blinkError(4);
    }

    // Initialize BLE
    if (!initBLE()) {
        Serial.println("CRITICAL: BLE initialization failed!");
        while (1) {
            blinkError(5, 100);
            delay(1000);
        }
    }

    Serial.println();
    Serial.println("--- Initialization Summary ---");
    handleStatusCommand();

    Serial.println();
    Serial.println("Setup complete. Waiting for BLE connection...");
    Serial.println("Serial commands: READ, DISCOVER, STATUS, REINIT");
    Serial.println("CMD protocol:");
    Serial.println("  CMD:READ:<sensor>           - Read sensor value");
    Serial.println("  CMD:STATUS                  - Get device status");
    Serial.println("  CMD:CONFIG:<param>:<value>  - Set configuration");
    Serial.println("  CMD:SCHEDULE:<sensor>:<ms>  - Schedule periodic reads");
    Serial.println("  CMD:LIST_OUTPUTS            - List controllable outputs");
    Serial.println("  CMD:SET:<output>:<on|off>   - Control an output");
    Serial.println("  CMD:GET:<output>            - Get output state");
    Serial.println();

    // Indicate ready status
    digitalWrite(LED_BUILTIN, HIGH);
    delay(100);
    digitalWrite(LED_BUILTIN, LOW);
}

// ============================================================================
// Main Loop
// ============================================================================

void loop() {
    // Always handle serial commands
    handleSerialCommands();

    // Process scheduled sensor readings
    processScheduledReadings();

    // Poll for BLE events
    BLE.poll();

    // Check for central connection
    BLEDevice central = BLE.central();

    if (central) {
        Serial.print("Connected to central: ");
        Serial.println(central.address());
        digitalWrite(LED_BUILTIN, HIGH);

        while (central.connected()) {
            handleSerialCommands();
            processScheduledReadings();

            unsigned long currentTime = millis();

            if (currentTime - lastSensorUpdate >= configuredUpdateInterval) {
                lastSensorUpdate = currentTime;

                updateIMUData();
                updateEnvironmentData();
                updatePressureData();
                updateAPDSData();
                updateAudioData();
            }

            BLE.poll();
        }

        Serial.print("Disconnected from central: ");
        Serial.println(central.address());
        digitalWrite(LED_BUILTIN, LOW);
        Serial.println("Waiting for new connection...");
    } else {
        // No BLE connection - still update sensor values for serial access
        unsigned long currentTime = millis();

        if (currentTime - lastSensorUpdate >= configuredUpdateInterval) {
            lastSensorUpdate = currentTime;
            updateSensorValues();
        }
    }
}
