#!/usr/bin/env python3
"""
Serial Communication Diagnostic Tool

This script tests serial communication with the Arduino sensor peripheral
to diagnose connection and protocol issues.

Usage:
    python serial_diagnostic.py [--port PORT] [--baud RATE] [--verbose]

Example:
    python serial_diagnostic.py --port /dev/cu.usbmodem14201 --verbose
"""

import argparse
import json
import re
import sys
import time
from datetime import datetime
from typing import Optional

try:
    import serial
    import serial.tools.list_ports
except ImportError:
    print("ERROR: pyserial is not installed. Run: pip install pyserial")
    sys.exit(1)


# Configuration matching the Arduino firmware
DEFAULT_BAUDRATE = 115200
COMMAND_TIMEOUT = 2.0
STARTUP_WAIT = 3.0

# Expected response patterns
CSV_PATTERN = re.compile(r'^-?\d+\.?\d*(?:,-?\d+\.?\d*){10,}$')
JSON_PATTERN = re.compile(r'^\{.*\}$')

# Non-data patterns (matching Python client)
NON_DATA_PATTERNS = [
    r'^setup\s*complete',
    r'^waiting\s+for\s+connection',
    r'^initializ',
    r'^ready',
    r'^debug:',
    r'^info:',
    r'^warning:',
    r'^error:',
    r'^connected',
    r'^disconnected',
    r'^starting',
    r'^booting',
    r'^\[',
    r'^#',
    r'^={5,}',  # Separator lines
    r'^nano\s+33',  # Arduino startup header
]
NON_DATA_REGEX = re.compile('|'.join(NON_DATA_PATTERNS), re.IGNORECASE)


class DiagnosticResult:
    """Container for diagnostic test results."""

    def __init__(self, name: str):
        self.name = name
        self.passed = False
        self.message = ""
        self.details: dict = {}
        self.duration_ms: float = 0

    def __str__(self) -> str:
        status = "PASS" if self.passed else "FAIL"
        return f"[{status}] {self.name}: {self.message} ({self.duration_ms:.1f}ms)"


class SerialDiagnostic:
    """Serial communication diagnostic tool."""

    def __init__(
        self,
        port: Optional[str] = None,
        baudrate: int = DEFAULT_BAUDRATE,
        verbose: bool = False,
    ):
        self.port = port
        self.baudrate = baudrate
        self.verbose = verbose
        self.serial: Optional[serial.Serial] = None
        self.results: list[DiagnosticResult] = []

    def log(self, message: str, level: str = "INFO") -> None:
        """Log a message with timestamp."""
        timestamp = datetime.now().strftime("%H:%M:%S.%f")[:-3]
        print(f"[{timestamp}] {level}: {message}")

    def log_verbose(self, message: str) -> None:
        """Log verbose message (only if verbose mode is enabled)."""
        if self.verbose:
            self.log(message, "DEBUG")

    def find_arduino_ports(self) -> list[str]:
        """Find all potential Arduino ports."""
        arduino_ports = []

        for port in serial.tools.list_ports.comports():
            port_info = f"{port.device} {port.description} {port.manufacturer or ''}".lower()

            # Check for Arduino identifiers
            identifiers = ['arduino', 'ch340', 'ch341', 'ftdi', 'usb serial',
                          'usbserial', 'usbmodem', 'acm']

            for identifier in identifiers:
                if identifier in port_info:
                    arduino_ports.append(port.device)
                    self.log_verbose(f"Found potential Arduino: {port.device} ({port.description})")
                    break

        return arduino_ports

    def run_test(self, name: str) -> DiagnosticResult:
        """Create a new diagnostic result."""
        result = DiagnosticResult(name)
        self.results.append(result)
        return result

    def test_port_detection(self) -> DiagnosticResult:
        """Test 1: Port Detection"""
        result = self.run_test("Port Detection")
        start = time.time()

        ports = self.find_arduino_ports()

        if not ports:
            result.message = "No Arduino ports found"
            result.details["available_ports"] = [p.device for p in serial.tools.list_ports.comports()]
        elif self.port and self.port not in ports:
            result.message = f"Specified port {self.port} not found in Arduino ports"
            result.details["arduino_ports"] = ports
            result.passed = False
        else:
            if not self.port:
                self.port = ports[0]
            result.message = f"Found Arduino at {self.port}"
            result.details["arduino_ports"] = ports
            result.passed = True

        result.duration_ms = (time.time() - start) * 1000
        return result

    def test_connection(self) -> DiagnosticResult:
        """Test 2: Serial Connection"""
        result = self.run_test("Serial Connection")
        start = time.time()

        if not self.port:
            result.message = "No port available (port detection failed)"
            result.duration_ms = (time.time() - start) * 1000
            return result

        try:
            self.serial = serial.Serial(
                port=self.port,
                baudrate=self.baudrate,
                timeout=COMMAND_TIMEOUT,
            )
            result.passed = True
            result.message = f"Connected at {self.baudrate} baud"
            result.details["port"] = self.port
            result.details["baudrate"] = self.baudrate
        except serial.SerialException as e:
            result.message = f"Connection failed: {e}"
            result.details["error"] = str(e)

        result.duration_ms = (time.time() - start) * 1000
        return result

    def test_startup_capture(self) -> DiagnosticResult:
        """Test 3: Capture Startup Messages"""
        result = self.run_test("Startup Message Capture")
        start = time.time()

        if not self.serial or not self.serial.is_open:
            result.message = "Not connected"
            result.duration_ms = (time.time() - start) * 1000
            return result

        self.log(f"Waiting {STARTUP_WAIT}s for Arduino startup messages...")

        startup_messages = []
        end_time = time.time() + STARTUP_WAIT

        while time.time() < end_time:
            if self.serial.in_waiting:
                try:
                    line = self.serial.readline().decode('utf-8', errors='replace').strip()
                    if line:
                        startup_messages.append(line)
                        self.log_verbose(f"Startup: {line}")
                except Exception as e:
                    self.log_verbose(f"Read error: {e}")

        result.details["startup_messages"] = startup_messages
        result.details["message_count"] = len(startup_messages)

        if startup_messages:
            result.passed = True
            result.message = f"Captured {len(startup_messages)} startup messages"
        else:
            result.passed = True  # No messages is also valid (might be already started)
            result.message = "No startup messages (Arduino may already be running)"

        result.duration_ms = (time.time() - start) * 1000
        return result

    def test_buffer_flush(self) -> DiagnosticResult:
        """Test 4: Buffer Flush"""
        result = self.run_test("Buffer Flush")
        start = time.time()

        if not self.serial or not self.serial.is_open:
            result.message = "Not connected"
            result.duration_ms = (time.time() - start) * 1000
            return result

        try:
            pending_before = self.serial.in_waiting
            self.serial.reset_input_buffer()
            pending_after = self.serial.in_waiting

            result.passed = True
            result.message = f"Flushed {pending_before} bytes"
            result.details["bytes_flushed"] = pending_before
            result.details["bytes_remaining"] = pending_after
        except Exception as e:
            result.message = f"Flush failed: {e}"

        result.duration_ms = (time.time() - start) * 1000
        return result

    def test_discover_command(self) -> DiagnosticResult:
        """Test 5: DISCOVER Command"""
        result = self.run_test("DISCOVER Command")
        start = time.time()

        if not self.serial or not self.serial.is_open:
            result.message = "Not connected"
            result.duration_ms = (time.time() - start) * 1000
            return result

        try:
            # Clear buffer
            self.serial.reset_input_buffer()

            # Send DISCOVER command
            command = "DISCOVER\n"
            self.log_verbose(f"Sending: {repr(command)}")
            self.serial.write(command.encode('utf-8'))
            self.serial.flush()

            # Wait for response
            time.sleep(0.1)

            # Read response
            response_lines = []
            timeout_time = time.time() + COMMAND_TIMEOUT

            while time.time() < timeout_time:
                if self.serial.in_waiting:
                    line = self.serial.readline().decode('utf-8', errors='replace').strip()
                    if line:
                        response_lines.append(line)
                        self.log_verbose(f"Response: {line}")

                        # Check if this is the JSON response we're looking for
                        if line.startswith('{'):
                            break
                else:
                    time.sleep(0.01)

            result.details["raw_responses"] = response_lines

            # Parse JSON response
            json_response = None
            for line in response_lines:
                if line.startswith('{'):
                    try:
                        json_response = json.loads(line)
                        break
                    except json.JSONDecodeError as e:
                        self.log_verbose(f"JSON parse error: {e}")

            if json_response:
                result.passed = True
                result.message = f"Discovered sensors: {json_response.get('sensors', [])}"
                result.details["parsed_response"] = json_response
            elif response_lines:
                result.message = f"Got response but not valid JSON: {response_lines}"
            else:
                result.message = "No response received (command may not be supported)"

        except Exception as e:
            result.message = f"Command failed: {e}"
            result.details["error"] = str(e)

        result.duration_ms = (time.time() - start) * 1000
        return result

    def test_read_command(self) -> DiagnosticResult:
        """Test 6: READ Command"""
        result = self.run_test("READ Command")
        start = time.time()

        if not self.serial or not self.serial.is_open:
            result.message = "Not connected"
            result.duration_ms = (time.time() - start) * 1000
            return result

        try:
            # Clear buffer
            self.serial.reset_input_buffer()

            # Send READ command
            command = "READ\n"
            self.log_verbose(f"Sending: {repr(command)}")
            self.serial.write(command.encode('utf-8'))
            self.serial.flush()

            # Wait for response
            time.sleep(0.1)

            # Read response
            response_lines = []
            timeout_time = time.time() + COMMAND_TIMEOUT

            while time.time() < timeout_time:
                if self.serial.in_waiting:
                    line = self.serial.readline().decode('utf-8', errors='replace').strip()
                    if line:
                        response_lines.append(line)
                        self.log_verbose(f"Response: {line}")

                        # Check if this looks like CSV data
                        if ',' in line and not NON_DATA_REGEX.match(line):
                            break
                else:
                    time.sleep(0.01)

            result.details["raw_responses"] = response_lines

            # Parse CSV response
            csv_response = None
            for line in response_lines:
                if ',' in line and not NON_DATA_REGEX.match(line):
                    parts = line.split(',')
                    try:
                        values = [float(v.strip()) for v in parts if v.strip()]
                        if len(values) >= 11:
                            csv_response = {
                                'temperature': values[0],
                                'humidity': values[1],
                                'accelerometer': {'x': values[2], 'y': values[3], 'z': values[4]},
                                'gyroscope': {'x': values[5], 'y': values[6], 'z': values[7]},
                                'magnetometer': {'x': values[8], 'y': values[9], 'z': values[10]},
                            }
                            if len(values) >= 12:
                                csv_response['audio_level'] = values[11]
                            break
                    except ValueError as e:
                        self.log_verbose(f"CSV parse error: {e}")

            if csv_response:
                result.passed = True
                result.message = f"Read successful: temp={csv_response['temperature']:.1f}C, humid={csv_response['humidity']:.1f}%"
                result.details["parsed_response"] = csv_response
            elif response_lines:
                result.message = f"Got response but not valid CSV: {response_lines}"
            else:
                result.message = "No response received"

        except Exception as e:
            result.message = f"Command failed: {e}"
            result.details["error"] = str(e)

        result.duration_ms = (time.time() - start) * 1000
        return result

    def test_rapid_reads(self, count: int = 5) -> DiagnosticResult:
        """Test 7: Rapid Sequential Reads"""
        result = self.run_test(f"Rapid Sequential Reads ({count}x)")
        start = time.time()

        if not self.serial or not self.serial.is_open:
            result.message = "Not connected"
            result.duration_ms = (time.time() - start) * 1000
            return result

        successful_reads = 0
        read_times = []
        errors = []

        for i in range(count):
            read_start = time.time()
            try:
                # Clear buffer
                self.serial.reset_input_buffer()

                # Send READ command
                self.serial.write(b"READ\n")
                self.serial.flush()

                # Wait and read
                time.sleep(0.1)

                timeout_time = time.time() + COMMAND_TIMEOUT
                while time.time() < timeout_time:
                    if self.serial.in_waiting:
                        line = self.serial.readline().decode('utf-8', errors='replace').strip()
                        if ',' in line and not NON_DATA_REGEX.match(line):
                            parts = line.split(',')
                            if len(parts) >= 11:
                                successful_reads += 1
                                read_times.append((time.time() - read_start) * 1000)
                                break
                    else:
                        time.sleep(0.01)
                else:
                    errors.append(f"Read {i+1} timed out")

            except Exception as e:
                errors.append(f"Read {i+1}: {e}")

            # Small delay between reads
            time.sleep(0.05)

        result.details["successful_reads"] = successful_reads
        result.details["total_reads"] = count
        result.details["read_times_ms"] = read_times
        result.details["errors"] = errors

        if successful_reads == count:
            avg_time = sum(read_times) / len(read_times) if read_times else 0
            result.passed = True
            result.message = f"All {count} reads successful (avg {avg_time:.1f}ms)"
        elif successful_reads > 0:
            result.message = f"{successful_reads}/{count} reads successful"
        else:
            result.message = f"All reads failed: {errors}"

        result.duration_ms = (time.time() - start) * 1000
        return result

    def test_unknown_command(self) -> DiagnosticResult:
        """Test 8: Unknown Command Handling"""
        result = self.run_test("Unknown Command Handling")
        start = time.time()

        if not self.serial or not self.serial.is_open:
            result.message = "Not connected"
            result.duration_ms = (time.time() - start) * 1000
            return result

        try:
            # Clear buffer
            self.serial.reset_input_buffer()

            # Send unknown command
            command = "UNKNOWN_TEST_COMMAND\n"
            self.log_verbose(f"Sending: {repr(command)}")
            self.serial.write(command.encode('utf-8'))
            self.serial.flush()

            # Wait for response
            time.sleep(0.5)

            # Check if any response
            response_lines = []
            while self.serial.in_waiting:
                line = self.serial.readline().decode('utf-8', errors='replace').strip()
                if line:
                    response_lines.append(line)

            result.details["raw_responses"] = response_lines

            # Arduino should silently ignore unknown commands
            if not response_lines:
                result.passed = True
                result.message = "Unknown command silently ignored (expected behavior)"
            else:
                result.message = f"Got unexpected response: {response_lines}"

        except Exception as e:
            result.message = f"Command failed: {e}"

        result.duration_ms = (time.time() - start) * 1000
        return result

    def test_buffer_overflow(self) -> DiagnosticResult:
        """Test 9: Buffer Overflow Protection"""
        result = self.run_test("Buffer Overflow Protection")
        start = time.time()

        if not self.serial or not self.serial.is_open:
            result.message = "Not connected"
            result.duration_ms = (time.time() - start) * 1000
            return result

        try:
            # Clear buffer
            self.serial.reset_input_buffer()

            # Send very long command (> 32 bytes)
            long_command = "A" * 100 + "\n"
            self.log_verbose(f"Sending {len(long_command)} byte command")
            self.serial.write(long_command.encode('utf-8'))
            self.serial.flush()

            # Wait
            time.sleep(0.5)

            # Check response
            response_lines = []
            while self.serial.in_waiting:
                line = self.serial.readline().decode('utf-8', errors='replace').strip()
                if line:
                    response_lines.append(line)

            result.details["raw_responses"] = response_lines

            # Now send a valid command to verify Arduino is still responsive
            self.serial.reset_input_buffer()
            self.serial.write(b"READ\n")
            self.serial.flush()
            time.sleep(0.2)

            still_responsive = False
            while self.serial.in_waiting:
                line = self.serial.readline().decode('utf-8', errors='replace').strip()
                if ',' in line:
                    still_responsive = True
                    break

            result.details["still_responsive"] = still_responsive

            if still_responsive:
                result.passed = True
                result.message = "Arduino handled overflow and remains responsive"
            else:
                result.message = "Arduino may be stuck after overflow"

        except Exception as e:
            result.message = f"Test failed: {e}"

        result.duration_ms = (time.time() - start) * 1000
        return result

    def run_all_tests(self) -> None:
        """Run all diagnostic tests."""
        print("\n" + "=" * 60)
        print("Serial Communication Diagnostic")
        print("=" * 60)
        print(f"Port: {self.port or 'Auto-detect'}")
        print(f"Baud Rate: {self.baudrate}")
        print(f"Verbose: {self.verbose}")
        print("=" * 60 + "\n")

        # Run tests in sequence
        tests = [
            self.test_port_detection,
            self.test_connection,
            self.test_startup_capture,
            self.test_buffer_flush,
            self.test_discover_command,
            self.test_read_command,
            self.test_rapid_reads,
            self.test_unknown_command,
            self.test_buffer_overflow,
        ]

        for test in tests:
            result = test()
            print(result)

            if self.verbose and result.details:
                for key, value in result.details.items():
                    if isinstance(value, list) and len(value) > 3:
                        print(f"    {key}: [{len(value)} items]")
                        for item in value[:3]:
                            print(f"      - {item}")
                        if len(value) > 3:
                            print(f"      ... and {len(value) - 3} more")
                    else:
                        print(f"    {key}: {value}")
            print()

        # Cleanup
        if self.serial and self.serial.is_open:
            self.serial.close()

        # Summary
        print("=" * 60)
        print("Summary")
        print("=" * 60)

        passed = sum(1 for r in self.results if r.passed)
        failed = len(self.results) - passed
        total_time = sum(r.duration_ms for r in self.results)

        print(f"Passed: {passed}/{len(self.results)}")
        print(f"Failed: {failed}/{len(self.results)}")
        print(f"Total Time: {total_time:.1f}ms")

        if failed > 0:
            print("\nFailed Tests:")
            for r in self.results:
                if not r.passed:
                    print(f"  - {r.name}: {r.message}")

        print("=" * 60)


def main():
    parser = argparse.ArgumentParser(
        description="Serial Communication Diagnostic Tool for Arduino Sensor Peripheral"
    )
    parser.add_argument(
        "--port", "-p",
        help="Serial port (e.g., /dev/cu.usbmodem14201, COM3). Auto-detects if not specified."
    )
    parser.add_argument(
        "--baud", "-b",
        type=int,
        default=DEFAULT_BAUDRATE,
        help=f"Baud rate (default: {DEFAULT_BAUDRATE})"
    )
    parser.add_argument(
        "--verbose", "-v",
        action="store_true",
        help="Enable verbose output"
    )
    parser.add_argument(
        "--list-ports",
        action="store_true",
        help="List all available serial ports and exit"
    )

    args = parser.parse_args()

    if args.list_ports:
        print("Available Serial Ports:")
        print("-" * 40)
        for port in serial.tools.list_ports.comports():
            print(f"  {port.device}")
            print(f"    Description: {port.description}")
            print(f"    Manufacturer: {port.manufacturer or 'N/A'}")
            print(f"    Hardware ID: {port.hwid}")
            print()
        return

    diagnostic = SerialDiagnostic(
        port=args.port,
        baudrate=args.baud,
        verbose=args.verbose,
    )

    diagnostic.run_all_tests()


if __name__ == "__main__":
    main()
