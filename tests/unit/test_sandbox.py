"""Tests for the code execution sandbox."""
import pytest
import base64
from iot_agent.sandbox import (
    execute_python_code,
    build_sandbox_globals,
    get_libraries_available,
    MATPLOTLIB_AVAILABLE,
    PANDAS_AVAILABLE,
    NUMPY_AVAILABLE,
)


class TestSandboxBasics:
    """Test basic sandbox functionality."""

    def test_simple_print(self):
        """Test that print output is captured."""
        code = 'print("Hello, World!")'
        output = execute_python_code(code)

        assert output.error is None
        assert "Hello, World!" in output.stdout
        assert output.stderr == ""

    def test_simple_result(self):
        """Test that result variable is captured."""
        code = 'result = 42'
        output = execute_python_code(code)

        assert output.error is None
        assert output.result == 42

    def test_underscore_result(self):
        """Test that _result variable is captured."""
        code = '_result = {"answer": 42}'
        output = execute_python_code(code)

        assert output.error is None
        assert output.result == {"answer": 42}

    def test_math_operations(self):
        """Test basic math operations."""
        code = '''
result = sum([1, 2, 3, 4, 5])
'''
        output = execute_python_code(code)

        assert output.error is None
        assert output.result == 15

    def test_list_comprehension(self):
        """Test list comprehension works."""
        code = '''
result = [x**2 for x in range(5)]
'''
        output = execute_python_code(code)

        assert output.error is None
        assert output.result == [0, 1, 4, 9, 16]


class TestSandboxSecurity:
    """Test sandbox security restrictions."""

    def test_no_file_access(self):
        """Test that file operations are blocked."""
        code = 'f = open("/etc/passwd", "r")'
        output = execute_python_code(code)

        assert output.error is not None
        # Should fail because 'open' is not in safe builtins

    def test_no_import(self):
        """Test that import statements are stripped."""
        # Imports are stripped as a safety measure (not errored)
        # The sandbox already provides pre-imported modules
        code = 'import os\nresult = 42'
        output = execute_python_code(code)

        # Should succeed (import stripped, code still runs)
        assert output.error is None
        assert output.result == 42

    def test_no_eval(self):
        """Test that eval is blocked."""
        code = 'result = eval("1 + 1")'
        output = execute_python_code(code)

        assert output.error is not None

    def test_no_exec(self):
        """Test that exec is blocked."""
        code = 'exec("print(1)")'
        output = execute_python_code(code)

        assert output.error is not None


class TestSandboxLibraries:
    """Test sandbox library availability."""

    def test_libraries_available(self):
        """Test get_libraries_available returns correct info."""
        libs = get_libraries_available()

        assert 'matplotlib' in libs
        assert 'pandas' in libs
        assert 'numpy' in libs

    @pytest.mark.skipif(not MATPLOTLIB_AVAILABLE, reason="matplotlib not installed")
    def test_matplotlib_available(self):
        """Test matplotlib is available in sandbox."""
        code = '''
import matplotlib
result = True
'''
        # Note: import won't work, but plt should be pre-injected
        code = '''
result = plt is not None
'''
        output = execute_python_code(code)

        assert output.error is None
        assert output.result is True

    @pytest.mark.skipif(not NUMPY_AVAILABLE, reason="numpy not installed")
    def test_numpy_available(self):
        """Test numpy is available in sandbox."""
        code = '''
arr = np.array([1, 2, 3])
result = arr.sum()
'''
        output = execute_python_code(code)

        assert output.error is None
        assert output.result == 6

    @pytest.mark.skipif(not PANDAS_AVAILABLE, reason="pandas not installed")
    def test_pandas_available(self):
        """Test pandas is available in sandbox."""
        code = '''
df = pd.DataFrame({'a': [1, 2, 3]})
result = df['a'].sum()
'''
        output = execute_python_code(code)

        assert output.error is None
        assert output.result == 6


class TestSandboxVisualization:
    """Test sandbox visualization capabilities."""

    @pytest.mark.skipif(not MATPLOTLIB_AVAILABLE, reason="matplotlib not installed")
    def test_figure_capture(self):
        """Test that matplotlib figures are captured."""
        code = '''
plt.figure()
plt.plot([1, 2, 3], [1, 4, 9])
plt.title("Test Chart")
'''
        output = execute_python_code(code)

        assert output.error is None
        assert len(output.images) == 1
        assert output.images[0]['format'] == 'png'
        # Verify it's valid base64
        decoded = base64.b64decode(output.images[0]['data'])
        # PNG files start with these bytes
        assert decoded[:4] == b'\x89PNG'

    @pytest.mark.skipif(not MATPLOTLIB_AVAILABLE, reason="matplotlib not installed")
    def test_multiple_figures(self):
        """Test that multiple figures are captured."""
        code = '''
plt.figure()
plt.plot([1, 2, 3])

plt.figure()
plt.bar([1, 2, 3], [4, 5, 6])
'''
        output = execute_python_code(code)

        assert output.error is None
        assert len(output.images) == 2

    @pytest.mark.skipif(not MATPLOTLIB_AVAILABLE, reason="matplotlib not installed")
    def test_figure_capture_with_plt_show(self):
        """Test that figures are captured even when plt.show() is called.

        LLM-generated code often calls plt.show() at the end of plotting code.
        Without special handling, this would close the figures before capture.
        Our sandbox overrides plt.show() to be a no-op so figures remain open.
        """
        code = '''
plt.figure()
plt.bar(['A', 'B', 'C'], [10, 20, 30])
plt.title("Test with plt.show()")
plt.show()  # This should NOT close the figure in the sandbox
'''
        output = execute_python_code(code)

        assert output.error is None
        # The figure should still be captured despite plt.show() being called
        assert len(output.images) == 1
        assert output.images[0]['format'] == 'png'
        # Verify it's valid base64 PNG
        decoded = base64.b64decode(output.images[0]['data'])
        assert decoded[:4] == b'\x89PNG'

    @pytest.mark.skipif(not MATPLOTLIB_AVAILABLE, reason="matplotlib not installed")
    def test_multiple_figures_with_plt_show(self):
        """Test multiple figures are captured when plt.show() is called after each."""
        code = '''
plt.figure()
plt.plot([1, 2, 3], [1, 4, 9])
plt.show()

plt.figure()
plt.bar([1, 2, 3], [4, 5, 6])
plt.show()
'''
        output = execute_python_code(code)

        assert output.error is None
        assert len(output.images) == 2


class TestSandboxSensorFunctions:
    """Test sandbox sensor function integration."""

    def test_sensor_functions_injected(self):
        """Test that sensor functions are available when provided."""
        # Create mock async sensor functions
        async def mock_list_sensors():
            return {"sensors": [], "total": 0}

        async def mock_read_sensors(sensor_types=None):
            return {"readings": {"temperature": {"value": 25.0}}}

        sensor_functions = {
            'list_sensors': mock_list_sensors,
            'read_sensors': mock_read_sensors,
        }

        code = '''
data = read_sensors()
result = data['readings']['temperature']['value']
'''
        output = execute_python_code(code, sensor_functions)

        assert output.error is None
        assert output.result == 25.0


class TestSandboxErrorHandling:
    """Test sandbox error handling."""

    def test_syntax_error(self):
        """Test that syntax errors are reported."""
        code = 'def foo('  # Incomplete function definition
        output = execute_python_code(code)

        assert output.error is not None
        assert 'SyntaxError' in output.error

    def test_runtime_error(self):
        """Test that runtime errors are reported."""
        code = 'result = 1 / 0'
        output = execute_python_code(code)

        assert output.error is not None
        assert 'ZeroDivisionError' in output.error

    def test_name_error(self):
        """Test that name errors are reported."""
        code = 'result = undefined_variable'
        output = execute_python_code(code)

        assert output.error is not None
        assert 'NameError' in output.error


class TestBuildSandboxGlobals:
    """Test sandbox globals building."""

    def test_basic_builtins_present(self):
        """Test that basic builtins are present."""
        globals_dict = build_sandbox_globals()

        assert 'print' in globals_dict['__builtins__']
        assert 'len' in globals_dict['__builtins__']
        assert 'sum' in globals_dict['__builtins__']
        assert 'range' in globals_dict['__builtins__']

    def test_dangerous_builtins_absent(self):
        """Test that dangerous builtins are absent."""
        globals_dict = build_sandbox_globals()
        builtins = globals_dict['__builtins__']

        assert 'open' not in builtins
        assert 'eval' not in builtins
        assert 'exec' not in builtins
        assert '__import__' not in builtins
        assert 'compile' not in builtins

    def test_math_module_present(self):
        """Test that math module is available."""
        globals_dict = build_sandbox_globals()

        assert 'math' in globals_dict

    def test_datetime_present(self):
        """Test that datetime is available."""
        globals_dict = build_sandbox_globals()

        assert 'datetime' in globals_dict
        assert 'timedelta' in globals_dict
