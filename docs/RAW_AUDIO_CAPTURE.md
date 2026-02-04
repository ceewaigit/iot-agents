# Raw Audio Capture - Arduino Firmware Guide

This document describes the Arduino firmware changes required to enable raw audio capture from the PDM microphone.

## Overview

The default Arduino firmware (`sensor_peripheral.ino`) only sends processed `audio_level` (dB) values. To enable raw audio capture for analysis, transcription, or other audio processing, the firmware needs modifications to stream raw PCM samples.

## Current Implementation

The existing firmware:
- Uses PDM library to read from MP34DT06JTR microphone
- Samples at 16kHz, mono, with 256-sample buffer
- Calculates RMS and converts to dB level (0-100)
- Sends single float `audio_level` via BLE characteristic or serial

## Required Changes for Raw Audio Streaming

### Option 1: Serial Interface (Recommended)

Serial is better suited for bulk audio transfer due to higher bandwidth.

#### Add New Command Handler

Add this to the Arduino sketch:

```cpp
// Audio streaming configuration
static const int AUDIO_STREAM_BUFFER_SIZE = 512;  // Samples per chunk
static bool audioStreamingActive = false;
static unsigned long audioStreamDuration = 0;
static unsigned long audioStreamStartTime = 0;
static int16_t audioStreamBuffer[AUDIO_STREAM_BUFFER_SIZE];

/**
 * Handle AUDIO command - stream raw PDM samples
 * Command format: AUDIO <duration_ms>
 * Response: AUDIO_START <num_samples> <sample_rate>
 *           <binary audio data in chunks>
 *           AUDIO_END
 */
void handleAudioCommand(const char* args) {
    // Parse duration in milliseconds
    int duration_ms = atoi(args);
    if (duration_ms < 100 || duration_ms > 10000) {
        Serial.println("ERROR: Duration must be 100-10000 ms");
        return;
    }

    int sample_rate = 16000;
    int total_samples = (duration_ms * sample_rate) / 1000;

    // Send start marker
    Serial.print("AUDIO_START ");
    Serial.print(total_samples);
    Serial.print(" ");
    Serial.println(sample_rate);

    // Stream audio data
    unsigned long start_time = millis();
    int samples_sent = 0;

    while (samples_sent < total_samples) {
        // Wait for PDM data
        if (pdmDataReady) {
            pdmDataReady = false;

            // Send raw samples as binary
            int samples_to_send = min(PDM_BUFFER_SIZE, total_samples - samples_sent);
            Serial.write((uint8_t*)pdmBuffer, samples_to_send * 2);

            samples_sent += samples_to_send;
        }

        // Check for timeout
        if (millis() - start_time > duration_ms + 1000) {
            break;
        }
    }

    // Send end marker
    Serial.println("AUDIO_END");
}
```

#### Update Command Processing

Modify `processSerialCommand()`:

```cpp
void processSerialCommand(const char* command) {
    String cmd = String(command);
    cmd.trim();

    // Check for AUDIO command with arguments
    if (cmd.startsWith("AUDIO ") || cmd.startsWith("audio ")) {
        handleAudioCommand(cmd.substring(6).c_str());
        return;
    }

    cmd.toUpperCase();

    if (cmd == "READ") {
        handleReadCommand();
    } else if (cmd == "DISCOVER") {
        handleDiscoverCommand();
    }
}
```

### Option 2: BLE Interface

BLE has MTU limitations but works for short captures over wireless.

#### Add New BLE Characteristics

Add these UUIDs and characteristics:

```cpp
// Audio streaming characteristic UUIDs
const char* AUDIO_STREAM_UUID = "19B10009-E8F2-537E-4F6C-D104768A1214";
const char* AUDIO_CONTROL_UUID = "19B1000A-E8F2-537E-4F6C-D104768A1214";

// Characteristics
BLECharacteristic audioStreamChar(AUDIO_STREAM_UUID, BLENotify, 244);  // MTU size
BLECharacteristic audioControlChar(AUDIO_CONTROL_UUID, BLEWrite, 4);    // Duration command
```

#### Add Characteristics to Service

In `initBLE()`:

```cpp
sensorService.addCharacteristic(audioStreamChar);
sensorService.addCharacteristic(audioControlChar);
```

#### Handle Audio Control Writes

Add callback for audio control:

```cpp
void onAudioControlWritten(BLEDevice central, BLECharacteristic characteristic) {
    if (characteristic.valueLength() >= 4) {
        uint8_t* data = (uint8_t*)characteristic.value();
        uint32_t duration_ms = data[0] | (data[1] << 8) | (data[2] << 16) | (data[3] << 24);

        // Start audio streaming
        startBLEAudioStream(duration_ms);
    }
}

void startBLEAudioStream(uint32_t duration_ms) {
    int sample_rate = 16000;
    unsigned long start_time = millis();
    unsigned long end_time = start_time + duration_ms;

    while (millis() < end_time) {
        if (pdmDataReady) {
            pdmDataReady = false;

            // Send in chunks that fit MTU
            // Max MTU is typically 244 bytes = 122 samples
            int chunk_size = min(122, PDM_BUFFER_SIZE);
            for (int i = 0; i < PDM_BUFFER_SIZE; i += chunk_size) {
                int samples = min(chunk_size, PDM_BUFFER_SIZE - i);
                audioStreamChar.writeValue((uint8_t*)&pdmBuffer[i], samples * 2);
            }
        }
        BLE.poll();
    }

    // Send end marker (0xFFFFFFFF)
    uint8_t end_marker[4] = {0xFF, 0xFF, 0xFF, 0xFF};
    audioStreamChar.writeValue(end_marker, 4);
}
```

Register the callback in `setup()`:

```cpp
audioControlChar.setEventHandler(BLEWritten, onAudioControlWritten);
```

## Memory Considerations

The Arduino Nano 33 BLE has limited RAM. Consider:

1. **Buffer Size**: Keep PDM buffer at 256 samples (512 bytes)
2. **Streaming**: Send data immediately, don't accumulate
3. **Duration Limits**:
   - Serial: Up to 10 seconds
   - BLE: Up to 5 seconds (bandwidth limited)

## Testing

### Serial Test

```bash
# Connect to Arduino serial port
screen /dev/cu.usbmodem* 115200

# Send audio capture command
AUDIO 1000

# Should see:
# AUDIO_START 16000 16000
# <binary data>
# AUDIO_END
```

### Python Test

```python
from iot_agent.hardware.serial_client import SerialClient

async def test_audio():
    async with SerialClient() as client:
        audio = await client.capture_audio(1.0)
        print(f"Captured {audio.num_samples} samples")
        print(f"Duration: {audio.duration_seconds}s")
```

## Protocol Summary

### Serial Protocol

| Direction | Format |
|-----------|--------|
| Request | `AUDIO <duration_ms>\n` |
| Response Start | `AUDIO_START <num_samples> <sample_rate>\n` |
| Response Data | `<binary 16-bit PCM samples>` |
| Response End | `AUDIO_END\n` |

### BLE Protocol

| Characteristic | Direction | Format |
|----------------|-----------|--------|
| AUDIO_CONTROL | Write | 4-byte little-endian uint32 (duration_ms) |
| AUDIO_STREAM | Notify | Binary 16-bit PCM chunks, end with 0xFFFFFFFF |

## Error Handling

The firmware should respond with errors for:
- Invalid duration (< 100ms or > 10000ms)
- PDM initialization failure
- Buffer overflow

Error response format:
```
ERROR: <message>
```

## Complete Modified Firmware

See `sensor_peripheral_audio.ino` in the arduino folder for a complete implementation with raw audio streaming support.
