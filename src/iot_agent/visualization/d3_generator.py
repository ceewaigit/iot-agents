"""D3.js visualization generator for IoT data."""

import json
import webbrowser
from datetime import datetime
from pathlib import Path
from typing import Any

from .templates import BASE_TEMPLATE


class D3VisualizationGenerator:
    """Generates interactive D3.js visualizations from IoT data."""

    def __init__(self, output_dir: Path, auto_open: bool = False):
        """
        Initialize the D3 visualization generator.

        Args:
            output_dir: Directory where generated HTML files will be saved.
            auto_open: Whether to automatically open generated visualizations in browser.
        """
        self.output_dir = Path(output_dir)
        self.auto_open = auto_open
        self.output_dir.mkdir(parents=True, exist_ok=True)

    async def generate_html(
        self,
        d3_code: str,
        data: dict[str, Any],
        title: str = "IoT Visualization",
        width: int = 800,
        height: int = 500,
    ) -> dict[str, Any]:
        """
        Generate an HTML file with embedded D3.js visualization.

        Args:
            d3_code: D3.js code to render the visualization.
            data: Data dictionary to be embedded as JSON in the visualization.
            title: Title of the visualization.
            width: Width of the chart container in pixels.
            height: Height of the chart container in pixels.

        Returns:
            Dictionary containing:
                - success: Whether generation was successful
                - file_path: Absolute path to the generated HTML file
                - url: File URL for opening in browser
                - auto_opened: Whether the file was automatically opened
        """
        try:
            # Generate unique filename with timestamp
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            safe_title = "".join(c if c.isalnum() or c in "-_" else "_" for c in title)
            filename = f"{safe_title}_{timestamp}.html"
            file_path = self.output_dir / filename

            # Render the template
            html_content = self._render_template(
                d3_code=d3_code,
                data=data,
                title=title,
                width=width,
                height=height,
            )

            # Write the file
            file_path.write_text(html_content, encoding="utf-8")

            # Prepare file URL
            file_url = file_path.as_uri()

            # Optionally open in browser
            auto_opened = False
            if self.auto_open:
                try:
                    webbrowser.open(file_url)
                    auto_opened = True
                except Exception:
                    # Browser opening failed, but file generation succeeded
                    pass

            return {
                "success": True,
                "file_path": str(file_path.absolute()),
                "url": file_url,
                "auto_opened": auto_opened,
            }

        except Exception as e:
            return {
                "success": False,
                "file_path": None,
                "url": None,
                "auto_opened": False,
                "error": str(e),
            }

    def _render_template(
        self,
        d3_code: str,
        data: dict[str, Any],
        title: str,
        width: int,
        height: int,
    ) -> str:
        """
        Render the HTML template with provided values.

        Args:
            d3_code: D3.js visualization code.
            data: Data to embed as JSON.
            title: Page title.
            width: Chart width.
            height: Chart height.

        Returns:
            Rendered HTML string.
        """
        # Serialize data to JSON with proper formatting
        data_json = json.dumps(data, indent=2, default=str)

        # Replace template placeholders
        html = BASE_TEMPLATE.replace("{{TITLE}}", self._escape_html(title))
        html = html.replace("{{WIDTH}}", str(width))
        html = html.replace("{{HEIGHT}}", str(height))
        html = html.replace("{{DATA}}", data_json)
        html = html.replace("{{D3_CODE}}", d3_code)

        return html

    @staticmethod
    def _escape_html(text: str) -> str:
        """Escape HTML special characters in text."""
        return (
            text.replace("&", "&amp;")
            .replace("<", "&lt;")
            .replace(">", "&gt;")
            .replace('"', "&quot;")
            .replace("'", "&#39;")
        )
