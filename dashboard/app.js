let ws;
const AUTH_TOKEN = 'devtoken123';
const statusElement = document.getElementById('connection-status');

function connectWebSocket() {
    statusElement.textContent = 'Connecting...';
    statusElement.style.color = '#fbbf24';

    ws = new WebSocket(`ws://${window.location.host}/ws`);

    ws.onopen = function() {
        statusElement.textContent = 'Connected';
        statusElement.style.color = '#10b981';
        logEvent('WebSocket connected', 'normal');
    };

    ws.onmessage = function(event) {
        try {
            systemState = JSON.parse(event.data);
            updateDashboard();
        } catch (error) {
            logEvent('Failed to parse websocket message', 'alert');
            console.error('WS parse error', error, event.data);
        }
    };

    ws.onclose = function() {
        statusElement.textContent = 'Disconnected - retrying';
        statusElement.style.color = '#ef4444';
        logEvent('WebSocket disconnected, reconnecting...', 'alert');
        setTimeout(connectWebSocket, 1000);
    };

    ws.onerror = function(event) {
        statusElement.textContent = 'Connection error';
        statusElement.style.color = '#ef4444';
        logEvent('WebSocket error occurred', 'alert');
        console.error('WebSocket error', event);
    };
}

window.addEventListener('load', connectWebSocket);

// Canvas setup for Drone Mesh
const canvas = document.getElementById('meshCanvas');
const ctx = canvas.getContext('2d');
const twinCanvas = document.getElementById('twinCanvas');
const twinCtx = twinCanvas.getContext('2d');

// Chart setup for Spectrogram
const chartCtx = document.getElementById('spectrogramChart').getContext('2d');
const spectrogramChart = new Chart(chartCtx, {
    type: 'bar',
    data: {
        labels: Array.from({length: 10}, (_, i) => `CH${i}`),
        datasets: [{
            label: 'Signal Strength (dBm)',
            data: new Array(10).fill(-100),
            backgroundColor: 'rgba(59, 130, 246, 0.5)',
            borderColor: 'rgba(59, 130, 246, 1)',
            borderWidth: 1
        }]
    },
    options: {
        responsive: true,
        animation: false,
        scales: {
            y: {
                min: -100,
                max: 0,
                grid: { color: 'rgba(255, 255, 255, 0.1)' }
            },
            x: {
                grid: { color: 'rgba(255, 255, 255, 0.1)' }
            }
        },
        plugins: {
            legend: { display: false }
        }
    }
});

let systemState = null;

function sendMessage(message) {
    if (!ws || ws.readyState !== WebSocket.OPEN) {
        logEvent('Cannot send command: WebSocket is not open', 'alert');
        return;
    }
    message.auth_token = AUTH_TOKEN;
    ws.send(JSON.stringify(message));
}

function setJammer(type) {
    sendMessage({ action: "set_jammer", jammer_type: type });
    logEvent(`User simulated jammer type: ${type}`, type === 0 ? 'normal' : 'alert');
}

function mitigateChannel(droneId, channel) {
    sendMessage({ action: "mitigate", drone_id: droneId, channel: channel });
    logEvent(`RL Agent switched drone ${droneId} to Channel ${channel}`, 'mitigation');
}

function logEvent(message, type = 'normal') {
    const log = document.getElementById('mitigation-log');
    const li = document.createElement('li');
    li.textContent = `[${new Date().toLocaleTimeString()}] ${message}`;
    if (type !== 'normal') li.classList.add(type);
    log.prepend(li);
    
    if (log.children.length > 20) {
        log.removeChild(log.lastChild);
    }
}

function applyRecommendation() {
    if (!systemState || !systemState.recommendation) return;
    const recommendation = systemState.recommendation;
    sendMessage({
        action: 'mitigate',
        drone_id: recommendation.drone_id,
        channel: recommendation.channel
    });
    logEvent(`Applied recommended mitigation to drone ${recommendation.drone_id} on channel ${recommendation.channel}`, 'mitigation');
}

function applyChannelHop() {
    const droneId = parseInt(document.getElementById('adaptive-drone-select').value, 10);
    const channel = parseInt(document.getElementById('adaptive-channel-input').value, 10);
    if (!Number.isFinite(droneId) || !Number.isFinite(channel)) {
        logEvent('Adaptive command requires a valid drone and channel', 'alert');
        return;
    }
    sendMessage({
        action: 'mitigate',
        drone_id: droneId,
        channel: channel
    });
    logEvent(`Adaptive channel hop sent to drone ${droneId} → CH${channel}`, 'mitigation');
}

function boostPower() {
    const droneId = parseInt(document.getElementById('adaptive-drone-select').value, 10);
    const powerDbm = parseFloat(document.getElementById('adaptive-power-input').value);
    if (!Number.isFinite(droneId) || !Number.isFinite(powerDbm)) {
        logEvent('Adaptive power command requires a valid drone and power value', 'alert');
        return;
    }
    sendMessage({
        action: 'adjust_power',
        drone_id: droneId,
        power_dbm: powerDbm
    });
    logEvent(`Power boost requested for drone ${droneId} to ${powerDbm} dBm`, 'mitigation');
}

function populateDroneSelect() {
    const select = document.getElementById('adaptive-drone-select');
    if (!select) return;
    const drones = systemState ? Object.values(systemState.drones) : [];
    select.innerHTML = drones.map(drone => `<option value="${drone.id}">Drone ${drone.id}</option>`).join('');
}

function applyLayoutSpacing(nodes, minSeparation = 120, iterations = 4) {
    for (let pass = 0; pass < iterations; pass++) {
        let moved = false;
        for (let i = 0; i < nodes.length; i++) {
            for (let j = i + 1; j < nodes.length; j++) {
                const a = nodes[i];
                const b = nodes[j];
                const dx = b.drawX - a.drawX;
                const dy = b.drawY - a.drawY;
                const distance = Math.max(1, Math.hypot(dx, dy));
                const overlap = minSeparation - distance;
                if (overlap > 0) {
                    const shift = overlap * 0.5;
                    const ux = dx / distance;
                    const uy = dy / distance;
                    a.drawX -= ux * shift;
                    a.drawY -= uy * shift;
                    b.drawX += ux * shift;
                    b.drawY += uy * shift;
                    moved = true;
                }
            }
        }
        if (!moved) break;
    }
}

function updateDashboard() {
    if (!systemState) return;

    spectrogramChart.data.datasets[0].data = systemState.spectrogram_summary;
    
    const bgColors = new Array(10).fill('rgba(59, 130, 246, 0.5)');
    if (systemState.jammer_type !== 0 && systemState.jammer_channel !== null) {
        bgColors[systemState.jammer_channel] = 'rgba(239, 68, 68, 0.8)';
    }
    spectrogramChart.data.datasets[0].backgroundColor = bgColors;
    spectrogramChart.update();

    const threatDiv = document.getElementById('detected-threat');
    const label = systemState?.threat_prediction?.label ?? 'UNKNOWN';
    const confidence = systemState?.threat_prediction?.confidence ?? 0;
    if (systemState.threat_prediction && systemState.threat_prediction.type !== 0) {
        threatDiv.className = 'threat-level danger';
        threatDiv.textContent = `DETECTED: ${label} (${Math.round(confidence * 100)}% confidence)`;
    } else {
        threatDiv.className = 'threat-level safe';
        threatDiv.textContent = 'NO THREAT DETECTED';
    }

    const recommendationCard = document.getElementById('recommendation-card');
    const applyButton = document.getElementById('apply-recommendation');
    if (systemState.recommendation) {
        recommendationCard.textContent = `Drone ${systemState.recommendation.drone_id} → Channel ${systemState.recommendation.channel}`;
        recommendationCard.className = 'recommendation-card active';
        applyButton.disabled = false;
    } else {
        recommendationCard.textContent = 'No recommended mitigation at this time';
        recommendationCard.className = 'recommendation-card';
        applyButton.disabled = true;
    }

    const healthMetrics = document.getElementById('health-metrics');
    const securityStatus = document.getElementById('security-status');
    const historyList = document.getElementById('recommendation-history');

    if (healthMetrics && systemState.network_health) {
        healthMetrics.innerHTML = `
            <div class="metric-card" data-metric="connected"><span>Connected</span><strong>${systemState.network_health.connected}/${systemState.network_health.total}</strong></div>
            <div class="metric-card" data-metric="jammed"><span>Jammed</span><strong>${systemState.network_health.jammed}</strong></div>
            <div class="metric-card" data-metric="relayed"><span>Relayed</span><strong>${systemState.network_health.relayed}</strong></div>
            <div class="metric-card" data-metric="health"><span>Health Score</span><strong>${systemState.network_health.health_score}</strong></div>
        `;
        healthMetrics.querySelectorAll('.metric-card').forEach(card => {
            card.addEventListener('click', () => {
                const metric = card.dataset.metric;
                const values = {
                    connected: `Connected drones: ${systemState.network_health.connected}/${systemState.network_health.total}`,
                    jammed: `Jammed drones: ${systemState.network_health.jammed}`,
                    relayed: `Relayed drones: ${systemState.network_health.relayed}`,
                    health: `Network health score: ${systemState.network_health.health_score}`
                };
                logEvent(values[metric] || 'Metric selected', 'normal');
            });
        });
    }

    if (securityStatus && systemState.network_health) {
        const statusClass = systemState.network_health.security_status.toLowerCase();
        securityStatus.className = `security-status ${statusClass}`;
        securityStatus.textContent = `Link security is ${systemState.network_health.security_status}. Signal quality ${systemState.network_health.avg_signal_quality}%.`;
    }

    if (historyList) {
        historyList.innerHTML = '';
        const history = systemState.recommendation_history || [];
        if (history.length === 0) {
            const empty = document.createElement('li');
            empty.textContent = 'No mitigation actions recommended yet.';
            historyList.appendChild(empty);
        } else {
            history.slice(0, 5).forEach(entry => {
                const li = document.createElement('li');
                li.textContent = `${entry.timestamp} — Drone ${entry.drone_id} → CH${entry.channel} (${entry.reason})`;
                historyList.appendChild(li);
            });
        }
    }

    const edgeAlerts = document.getElementById('edge-alerts');
    if (edgeAlerts && systemState.edge_ai) {
        const suspicious = systemState.edge_ai.top_suspicious.map(d => `D${d.drone_id}(${d.anomaly_score}, drift:${d.gps_drift})`).join(', ');
        edgeAlerts.innerHTML = `
            <div class="edge-alert-card">
                <strong>${systemState.edge_ai.alert_level} edge alert</strong>
                <div>Risk score: ${systemState.edge_ai.risk_score}</div>
                <div>Suspicious: ${suspicious || 'none'}</div>
            </div>
        `;
        edgeAlerts.onclick = () => {
            logEvent(`Edge AI indicates ${systemState.edge_ai.alert_level} threat. Top suspicious drones: ${suspicious}`,'alert');
        };
    }

    const environmentStatus = document.getElementById('environment-status');
    const hardwareStatus = document.getElementById('hardware-status');
    if (environmentStatus && systemState.environment) {
        environmentStatus.innerHTML = `
            <div class="metric-card"><span>Terrain</span><strong>${systemState.environment.terrain_type}</strong></div>
            <div class="metric-card"><span>Obstacles</span><strong>${Math.round(systemState.environment.obstacle_density * 100)}%</strong></div>
            <div class="metric-card"><span>Rain</span><strong>${Math.round(systemState.environment.rain_intensity * 100)}%</strong></div>
            <div class="metric-card"><span>Multipath</span><strong>${Math.round(systemState.environment.multipath_factor * 100)}%</strong></div>
        `;
    }
    if (hardwareStatus && systemState.hardware_status) {
        hardwareStatus.className = `security-status ${(systemState.hardware_status.safe_mode ? 'degraded' : 'secure')}`;
        hardwareStatus.innerHTML = `
            Hardware mode: <strong>${systemState.hardware_status.mode}</strong><br>
            Pending commands: <strong>${systemState.hardware_status.command_queue}</strong><br>
            Telemetry buffer: <strong>${systemState.hardware_status.telemetry_buffer}</strong><br>
            Last action: <strong>${systemState.hardware_status.last_action ? systemState.hardware_status.last_action.action : 'none'}</strong>
        `;
    }

    populateDroneSelect();

    const statusElement = document.getElementById('connection-status');
    statusElement.textContent = systemState.threat_prediction && systemState.threat_prediction.type !== 0 ? 'Threat Detected' : 'System Active';
    statusElement.style.color = systemState.threat_prediction && systemState.threat_prediction.type !== 0 ? '#f97316' : '#10b981';

    ctx.clearRect(0, 0, canvas.width, canvas.height);
    ctx.strokeStyle = 'rgba(255, 255, 255, 0.2)';
    ctx.lineWidth = 1;
    const drones = Object.values(systemState.drones);
    const margin = 60;
    const xValues = drones.map(drone => drone.x);
    const yValues = drones.map(drone => drone.y);
    const xMin = Math.min(...xValues);
    const xMax = Math.max(...xValues);
    const yMin = Math.min(...yValues);
    const yMax = Math.max(...yValues);
    const xRange = xMax - xMin || 1;
    const yRange = yMax - yMin || 1;
    const scale = Math.min((canvas.width - margin * 2) / xRange, (canvas.height - margin * 2) / yRange);
    const xOffset = margin + ((canvas.width - margin * 2) - xRange * scale) / 2;
    const yOffset = margin + ((canvas.height - margin * 2) - yRange * scale) / 2;

    const transformed = drones.map(drone => ({
        ...drone,
        drawX: (drone.x - xMin) * scale + xOffset,
        drawY: (drone.y - yMin) * scale + yOffset
    }));

    applyLayoutSpacing(transformed, 140);
    transformed.forEach(node => {
        node.drawX = Math.min(canvas.width - margin, Math.max(margin, node.drawX));
        node.drawY = Math.min(canvas.height - margin, Math.max(margin, node.drawY));
    });

    for (let i = 0; i < transformed.length; i++) {
        for (let j = i + 1; j < transformed.length; j++) {
            const d1 = transformed[i];
            const d2 = transformed[j];
            const dx = d2.drawX - d1.drawX;
            const dy = d2.drawY - d1.drawY;
            const originalDistance = Math.hypot(d2.x - d1.x, d2.y - d1.y);
            const isRoute = d1.relay_to === d2.id || d2.relay_to === d1.id;

            ctx.beginPath();
            ctx.moveTo(d1.drawX, d1.drawY);
            ctx.lineTo(d2.drawX, d2.drawY);
            ctx.strokeStyle = isRoute ? 'rgba(251, 191, 36, 0.95)' : 'rgba(255, 255, 255, 0.18)';
            ctx.lineWidth = isRoute ? 2.5 : 1;
            ctx.setLineDash(isRoute ? [6, 6] : []);
            ctx.stroke();
            ctx.setLineDash([]);

            const midpointX = d1.drawX + dx * 0.5;
            const midpointY = d1.drawY + dy * 0.5;
            ctx.fillStyle = 'rgba(255, 255, 255, 0.8)';
            ctx.font = '12px Inter';
            ctx.fillText(`${Math.round(originalDistance)}m`, midpointX + 6, midpointY - 6);
        }
    }

    if (systemState.digital_twin) {
        drawDigitalTwin(systemState.digital_twin);
    }

    const detailsDiv = document.getElementById('drone-details');
    detailsDiv.innerHTML = '';
    
    transformed.forEach(drone => {
        const x = drone.drawX;
        const y = drone.drawY;
        
        ctx.beginPath();
        ctx.arc(x, y, 12, 0, 2 * Math.PI);
        ctx.fillStyle = drone.status === 'connected' ? '#10b981' : '#ef4444';
        ctx.fill();
        ctx.strokeStyle = '#fff';
        ctx.lineWidth = 2;
        ctx.stroke();
        
        ctx.fillStyle = '#fff';
        ctx.font = '14px Inter';
        ctx.fillText(`D${drone.id} (CH${drone.channel})`, x - 18, y - 18);

        const card = document.createElement('div');
        card.className = `drone-card ${drone.status === 'jammed' ? 'jammed' : ''}`;
        card.innerHTML = `
            <strong>Drone ${drone.id}</strong><br>
            CH: ${drone.channel}<br>
            Status: ${drone.status}<br>
            Signal: ${drone.signal_quality}%<br>
            Drift: ${drone.gps_drift}m<br>
            Secure: ${drone.secure_link ? 'Yes' : 'No'}
        `;
        detailsDiv.appendChild(card);
    });
}

function drawDigitalTwin(twinState) {
    twinCtx.clearRect(0, 0, twinCanvas.width, twinCanvas.height);
    if (!twinState || !twinState.drones) {
        return;
    }

    const drones = Object.values(twinState.drones);
    const margin = 40;
    const xValues = drones.map(drone => drone.x);
    const yValues = drones.map(drone => drone.y);
    const xMin = Math.min(...xValues);
    const xMax = Math.max(...xValues);
    const yMin = Math.min(...yValues);
    const yMax = Math.max(...yValues);
    const xRange = xMax - xMin || 1;
    const yRange = yMax - yMin || 1;
    const scale = Math.min((twinCanvas.width - margin * 2) / xRange, (twinCanvas.height - margin * 2) / yRange);
    const xOffset = margin + ((twinCanvas.width - margin * 2) - xRange * scale) / 2;
    const yOffset = margin + ((twinCanvas.height - margin * 2) - yRange * scale) / 2;

    const transformed = drones.map(drone => ({
        ...drone,
        drawX: (drone.x - xMin) * scale + xOffset,
        drawY: (drone.y - yMin) * scale + yOffset
    }));

    applyLayoutSpacing(transformed, 90);
    transformed.forEach(node => {
        node.drawX = Math.min(twinCanvas.width - margin, Math.max(margin, node.drawX));
        node.drawY = Math.min(twinCanvas.height - margin, Math.max(margin, node.drawY));
    });

    transformed.forEach((drone, index) => {
        transformed.slice(index + 1).forEach(other => {
            const isRoute = drone.relay_to === other.id || other.relay_to === drone.id;
            twinCtx.beginPath();
            twinCtx.moveTo(drone.drawX, drone.drawY);
            twinCtx.lineTo(other.drawX, other.drawY);
            twinCtx.strokeStyle = isRoute ? 'rgba(251, 191, 36, 0.85)' : 'rgba(147, 197, 253, 0.18)';
            twinCtx.lineWidth = isRoute ? 2 : 0.9;
            twinCtx.setLineDash(isRoute ? [4, 6] : []);
            twinCtx.stroke();
            twinCtx.setLineDash([]);
        });
    });

    transformed.forEach(drone => {
        twinCtx.beginPath();
        twinCtx.arc(drone.drawX, drone.drawY, 8, 0, 2 * Math.PI);
        twinCtx.fillStyle = drone.status === 'connected' ? '#38bdf8' : (drone.status === 'relayed' ? '#fbbf24' : '#fb7185');
        twinCtx.fill();
        twinCtx.strokeStyle = '#e2e8f0';
        twinCtx.lineWidth = 1.5;
        twinCtx.stroke();

        twinCtx.fillStyle = '#f8fafc';
        twinCtx.font = '12px Inter';
        twinCtx.fillText(`D${drone.id}`, drone.drawX + 10, drone.drawY + 4);
    });

    const twinDetails = document.getElementById('twin-details');
    if (twinDetails) {
        twinDetails.innerHTML = '';
        transformed.forEach(drone => {
            const card = document.createElement('div');
            card.className = `drone-card ${drone.status === 'jammed' ? 'jammed' : ''}`;
            card.innerHTML = `
                <strong>DT ${drone.id}</strong><br>
                CH: ${drone.channel}<br>
                Status: ${drone.status}<br>
                Signal: ${drone.signal_quality}%<br>
                Secure: ${drone.secure_link ? 'Yes' : 'No'}
            `;
            twinDetails.appendChild(card);
        });
    }
}
