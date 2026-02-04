"""D3.js visualization templates for IoT data."""

BASE_TEMPLATE = """<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>{{TITLE}}</title>
    <script src="https://d3js.org/d3.v7.min.js"></script>
    <style>
        :root {
            --bg-color: #ffffff;
            --text-color: #333333;
            --grid-color: #e0e0e0;
            --tooltip-bg: rgba(0, 0, 0, 0.8);
            --tooltip-text: #ffffff;
            --axis-color: #666666;
        }

        @media (prefers-color-scheme: dark) {
            :root {
                --bg-color: #1a1a2e;
                --text-color: #e0e0e0;
                --grid-color: #3a3a5a;
                --tooltip-bg: rgba(255, 255, 255, 0.9);
                --tooltip-text: #1a1a2e;
                --axis-color: #a0a0a0;
            }
        }

        * {
            margin: 0;
            padding: 0;
            box-sizing: border-box;
        }

        body {
            font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, Oxygen, Ubuntu, sans-serif;
            background-color: var(--bg-color);
            color: var(--text-color);
            min-height: 100vh;
            display: flex;
            flex-direction: column;
            align-items: center;
            padding: 20px;
        }

        h1 {
            margin-bottom: 20px;
            font-weight: 500;
            font-size: 1.5rem;
        }

        .chart-container {
            width: 100%;
            max-width: {{WIDTH}}px;
            height: {{HEIGHT}}px;
            position: relative;
            background-color: var(--bg-color);
            border-radius: 8px;
            box-shadow: 0 2px 10px rgba(0, 0, 0, 0.1);
            padding: 20px;
        }

        svg {
            width: 100%;
            height: 100%;
            overflow: visible;
        }

        .axis text {
            fill: var(--axis-color);
            font-size: 12px;
        }

        .axis line,
        .axis path {
            stroke: var(--grid-color);
        }

        .grid line {
            stroke: var(--grid-color);
            stroke-opacity: 0.5;
            stroke-dasharray: 2, 2;
        }

        .tooltip {
            position: absolute;
            padding: 10px 14px;
            background: var(--tooltip-bg);
            color: var(--tooltip-text);
            border-radius: 6px;
            font-size: 13px;
            pointer-events: none;
            opacity: 0;
            transition: opacity 0.2s ease;
            z-index: 1000;
            box-shadow: 0 4px 12px rgba(0, 0, 0, 0.15);
            max-width: 250px;
        }

        .tooltip.visible {
            opacity: 1;
        }

        .tooltip-title {
            font-weight: 600;
            margin-bottom: 4px;
        }

        .tooltip-value {
            font-size: 14px;
        }

        @media (max-width: 768px) {
            .chart-container {
                padding: 10px;
                height: auto;
                min-height: 300px;
            }

            h1 {
                font-size: 1.2rem;
            }
        }
    </style>
</head>
<body>
    <h1>{{TITLE}}</h1>
    <div class="chart-container" id="chart"></div>
    <div class="tooltip" id="tooltip"></div>

    <script>
        // Embedded data
        const DATA = {{DATA}};

        // Tooltip helper functions
        const tooltip = d3.select('#tooltip');

        function showTooltip(event, content) {
            tooltip
                .html(content)
                .classed('visible', true)
                .style('left', (event.pageX + 10) + 'px')
                .style('top', (event.pageY - 10) + 'px');
        }

        function hideTooltip() {
            tooltip.classed('visible', false);
        }

        function moveTooltip(event) {
            tooltip
                .style('left', (event.pageX + 10) + 'px')
                .style('top', (event.pageY - 10) + 'px');
        }

        // Format helpers
        function formatNumber(n, decimals = 2) {
            return typeof n === 'number' ? n.toFixed(decimals) : n;
        }

        function formatDate(d) {
            return new Date(d).toLocaleString();
        }

        // Chart dimensions
        const container = document.getElementById('chart');
        const margin = { top: 20, right: 30, bottom: 40, left: 50 };
        const width = container.clientWidth - margin.left - margin.right;
        const height = container.clientHeight - margin.top - margin.bottom;

        // Create SVG
        const svg = d3.select('#chart')
            .append('svg')
            .attr('viewBox', `0 0 ${container.clientWidth} ${container.clientHeight}`)
            .append('g')
            .attr('transform', `translate(${margin.left},${margin.top})`);

        // Custom D3 visualization code
        {{D3_CODE}}
    </script>
</body>
</html>
"""

CHART_TEMPLATES = {
    "time_series": """
        // Time Series Chart
        const parseTime = d3.timeParse(DATA.timeFormat || '%Y-%m-%dT%H:%M:%S');
        const data = DATA.values.map(d => ({
            date: typeof d.date === 'string' ? parseTime(d.date) || new Date(d.date) : new Date(d.date),
            value: +d.value,
            label: d.label || ''
        }));

        // Scales
        const x = d3.scaleTime()
            .domain(d3.extent(data, d => d.date))
            .range([0, width]);

        const y = d3.scaleLinear()
            .domain([0, d3.max(data, d => d.value) * 1.1])
            .nice()
            .range([height, 0]);

        // Grid
        svg.append('g')
            .attr('class', 'grid')
            .attr('transform', `translate(0,${height})`)
            .call(d3.axisBottom(x).tickSize(-height).tickFormat(''));

        svg.append('g')
            .attr('class', 'grid')
            .call(d3.axisLeft(y).tickSize(-width).tickFormat(''));

        // Axes
        svg.append('g')
            .attr('class', 'axis x-axis')
            .attr('transform', `translate(0,${height})`)
            .call(d3.axisBottom(x).ticks(6));

        svg.append('g')
            .attr('class', 'axis y-axis')
            .call(d3.axisLeft(y));

        // Line
        const line = d3.line()
            .x(d => x(d.date))
            .y(d => y(d.value))
            .curve(d3.curveMonotoneX);

        svg.append('path')
            .datum(data)
            .attr('fill', 'none')
            .attr('stroke', DATA.color || '#4a90d9')
            .attr('stroke-width', 2)
            .attr('d', line);

        // Area
        const area = d3.area()
            .x(d => x(d.date))
            .y0(height)
            .y1(d => y(d.value))
            .curve(d3.curveMonotoneX);

        svg.append('path')
            .datum(data)
            .attr('fill', DATA.color || '#4a90d9')
            .attr('fill-opacity', 0.1)
            .attr('d', area);

        // Points
        svg.selectAll('.dot')
            .data(data)
            .enter()
            .append('circle')
            .attr('class', 'dot')
            .attr('cx', d => x(d.date))
            .attr('cy', d => y(d.value))
            .attr('r', 4)
            .attr('fill', DATA.color || '#4a90d9')
            .on('mouseover', function(event, d) {
                d3.select(this).attr('r', 6);
                showTooltip(event, `
                    <div class="tooltip-title">${formatDate(d.date)}</div>
                    <div class="tooltip-value">${d.label ? d.label + ': ' : ''}${formatNumber(d.value)} ${DATA.unit || ''}</div>
                `);
            })
            .on('mousemove', moveTooltip)
            .on('mouseout', function() {
                d3.select(this).attr('r', 4);
                hideTooltip();
            });

        // Y-axis label
        if (DATA.yLabel) {
            svg.append('text')
                .attr('transform', 'rotate(-90)')
                .attr('y', -margin.left + 15)
                .attr('x', -height / 2)
                .attr('text-anchor', 'middle')
                .style('fill', 'var(--axis-color)')
                .text(DATA.yLabel);
        }
    """,

    "bar_chart": """
        // Bar Chart
        const data = DATA.values.map(d => ({
            label: d.label,
            value: +d.value
        }));

        // Scales
        const x = d3.scaleBand()
            .domain(data.map(d => d.label))
            .range([0, width])
            .padding(0.2);

        const y = d3.scaleLinear()
            .domain([0, d3.max(data, d => d.value) * 1.1])
            .nice()
            .range([height, 0]);

        // Color scale
        const color = d3.scaleOrdinal()
            .domain(data.map(d => d.label))
            .range(DATA.colors || d3.schemeTableau10);

        // Grid
        svg.append('g')
            .attr('class', 'grid')
            .call(d3.axisLeft(y).tickSize(-width).tickFormat(''));

        // Axes
        svg.append('g')
            .attr('class', 'axis x-axis')
            .attr('transform', `translate(0,${height})`)
            .call(d3.axisBottom(x))
            .selectAll('text')
            .attr('transform', 'rotate(-45)')
            .style('text-anchor', 'end');

        svg.append('g')
            .attr('class', 'axis y-axis')
            .call(d3.axisLeft(y));

        // Bars
        svg.selectAll('.bar')
            .data(data)
            .enter()
            .append('rect')
            .attr('class', 'bar')
            .attr('x', d => x(d.label))
            .attr('y', d => y(d.value))
            .attr('width', x.bandwidth())
            .attr('height', d => height - y(d.value))
            .attr('fill', d => color(d.label))
            .attr('rx', 4)
            .on('mouseover', function(event, d) {
                d3.select(this).attr('opacity', 0.8);
                showTooltip(event, `
                    <div class="tooltip-title">${d.label}</div>
                    <div class="tooltip-value">${formatNumber(d.value)} ${DATA.unit || ''}</div>
                `);
            })
            .on('mousemove', moveTooltip)
            .on('mouseout', function() {
                d3.select(this).attr('opacity', 1);
                hideTooltip();
            });

        // Value labels on bars
        if (DATA.showValues !== false) {
            svg.selectAll('.bar-label')
                .data(data)
                .enter()
                .append('text')
                .attr('class', 'bar-label')
                .attr('x', d => x(d.label) + x.bandwidth() / 2)
                .attr('y', d => y(d.value) - 5)
                .attr('text-anchor', 'middle')
                .style('fill', 'var(--text-color)')
                .style('font-size', '11px')
                .text(d => formatNumber(d.value, 1));
        }
    """,

    "gauge": """
        // Gauge Chart
        const value = DATA.value;
        const min = DATA.min || 0;
        const max = DATA.max || 100;
        const thresholds = DATA.thresholds || [
            { value: 33, color: '#4caf50' },
            { value: 66, color: '#ff9800' },
            { value: 100, color: '#f44336' }
        ];

        const gaugeWidth = Math.min(width, height);
        const radius = gaugeWidth / 2 - 20;
        const innerRadius = radius * 0.7;

        // Center the gauge
        const gaugeG = svg.append('g')
            .attr('transform', `translate(${width / 2},${height / 2 + 20})`);

        // Arc generator
        const arc = d3.arc()
            .innerRadius(innerRadius)
            .outerRadius(radius)
            .startAngle(-Math.PI / 2);

        // Background arc
        gaugeG.append('path')
            .datum({ endAngle: Math.PI / 2 })
            .style('fill', 'var(--grid-color)')
            .attr('d', arc);

        // Determine color based on value
        let gaugeColor = thresholds[0].color;
        const normalizedValue = ((value - min) / (max - min)) * 100;
        for (const t of thresholds) {
            if (normalizedValue <= t.value) {
                gaugeColor = t.color;
                break;
            }
        }

        // Value arc
        const valueAngle = -Math.PI / 2 + (Math.PI * (value - min) / (max - min));
        gaugeG.append('path')
            .datum({ endAngle: valueAngle })
            .style('fill', gaugeColor)
            .attr('d', arc);

        // Center text - value
        gaugeG.append('text')
            .attr('text-anchor', 'middle')
            .attr('dy', '-0.2em')
            .style('font-size', `${radius * 0.35}px`)
            .style('font-weight', 'bold')
            .style('fill', gaugeColor)
            .text(formatNumber(value, DATA.decimals || 1));

        // Center text - unit
        if (DATA.unit) {
            gaugeG.append('text')
                .attr('text-anchor', 'middle')
                .attr('dy', '1.2em')
                .style('font-size', `${radius * 0.15}px`)
                .style('fill', 'var(--axis-color)')
                .text(DATA.unit);
        }

        // Min/Max labels
        gaugeG.append('text')
            .attr('x', -radius)
            .attr('y', 15)
            .attr('text-anchor', 'middle')
            .style('font-size', '12px')
            .style('fill', 'var(--axis-color)')
            .text(min);

        gaugeG.append('text')
            .attr('x', radius)
            .attr('y', 15)
            .attr('text-anchor', 'middle')
            .style('font-size', '12px')
            .style('fill', 'var(--axis-color)')
            .text(max);

        // Label
        if (DATA.label) {
            gaugeG.append('text')
                .attr('text-anchor', 'middle')
                .attr('y', radius + 30)
                .style('font-size', '14px')
                .style('fill', 'var(--text-color)')
                .text(DATA.label);
        }
    """,

    "heatmap": """
        // Heatmap Chart
        const data = DATA.values;
        const xLabels = DATA.xLabels || [...new Set(data.map(d => d.x))];
        const yLabels = DATA.yLabels || [...new Set(data.map(d => d.y))];

        // Scales
        const x = d3.scaleBand()
            .domain(xLabels)
            .range([0, width])
            .padding(0.05);

        const y = d3.scaleBand()
            .domain(yLabels)
            .range([0, height])
            .padding(0.05);

        const colorScale = d3.scaleSequential()
            .domain(DATA.colorDomain || [d3.min(data, d => d.value), d3.max(data, d => d.value)])
            .interpolator(DATA.colorScheme === 'cool' ? d3.interpolateCool :
                         DATA.colorScheme === 'warm' ? d3.interpolateWarm :
                         DATA.colorScheme === 'viridis' ? d3.interpolateViridis :
                         d3.interpolateYlOrRd);

        // Axes
        svg.append('g')
            .attr('class', 'axis x-axis')
            .attr('transform', `translate(0,${height})`)
            .call(d3.axisBottom(x))
            .selectAll('text')
            .attr('transform', 'rotate(-45)')
            .style('text-anchor', 'end');

        svg.append('g')
            .attr('class', 'axis y-axis')
            .call(d3.axisLeft(y));

        // Cells
        svg.selectAll('.cell')
            .data(data)
            .enter()
            .append('rect')
            .attr('class', 'cell')
            .attr('x', d => x(d.x))
            .attr('y', d => y(d.y))
            .attr('width', x.bandwidth())
            .attr('height', y.bandwidth())
            .attr('fill', d => colorScale(d.value))
            .attr('rx', 2)
            .on('mouseover', function(event, d) {
                d3.select(this).attr('stroke', 'var(--text-color)').attr('stroke-width', 2);
                showTooltip(event, `
                    <div class="tooltip-title">${d.x} / ${d.y}</div>
                    <div class="tooltip-value">${formatNumber(d.value)} ${DATA.unit || ''}</div>
                `);
            })
            .on('mousemove', moveTooltip)
            .on('mouseout', function() {
                d3.select(this).attr('stroke', 'none');
                hideTooltip();
            });

        // Color legend
        const legendWidth = 200;
        const legendHeight = 10;
        const legendX = width - legendWidth;
        const legendY = -margin.top + 5;

        const legendScale = d3.scaleLinear()
            .domain(colorScale.domain())
            .range([0, legendWidth]);

        const legendAxis = d3.axisBottom(legendScale)
            .ticks(5)
            .tickSize(legendHeight + 3);

        const defs = svg.append('defs');
        const gradient = defs.append('linearGradient')
            .attr('id', 'heatmap-gradient');

        gradient.selectAll('stop')
            .data(d3.range(0, 1.1, 0.1))
            .enter()
            .append('stop')
            .attr('offset', d => d * 100 + '%')
            .attr('stop-color', d => colorScale(colorScale.domain()[0] + d * (colorScale.domain()[1] - colorScale.domain()[0])));

        svg.append('rect')
            .attr('x', legendX)
            .attr('y', legendY)
            .attr('width', legendWidth)
            .attr('height', legendHeight)
            .attr('fill', 'url(#heatmap-gradient)')
            .attr('rx', 2);

        svg.append('g')
            .attr('class', 'axis legend-axis')
            .attr('transform', `translate(${legendX},${legendY})`)
            .call(legendAxis)
            .select('.domain')
            .remove();
    """
}
