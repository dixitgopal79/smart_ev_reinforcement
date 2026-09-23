/* =========================================================
   SMART EV REINFORCEMENT
   Frontend Application
   ========================================================= */

const $ = (selector) => document.querySelector(selector);

let network = null;
let result = null;

let frame = 0;
let socChart = null;
let rewardChart = null;
let animationTimer = null;


/* =========================================================
   API
========================================================= */

async function api(path, options = {}) {
    try {
        const response = await fetch(path, {
            headers: {
                "Content-Type": "application/json",
                ...(options.headers || {})
            },
            ...options
        });

        let data;

        try {
            data = await response.json();
        } catch {
            throw new Error("Invalid response received from server.");
        }

        if (!response.ok) {
            throw new Error(
                data.detail ||
                data.message ||
                "Request failed."
            );
        }

        return data;

    } catch (error) {

        if (error.name === "TypeError") {
            throw new Error(
                "Backend server is not reachable. Please start FastAPI."
            );
        }

        throw error;
    }
}


/* =========================================================
   UTILITY FUNCTIONS
========================================================= */

function percentage(value) {
    return `${(Number(value) * 100).toFixed(1)}%`;
}


function number(value, digits = 2) {
    const n = Number(value);

    if (Number.isNaN(n)) {
        return "0.00";
    }

    return n.toFixed(digits);
}


function escapeHTML(value) {

    return String(value ?? "").replace(
        /[&<>"]/g,
        character => ({
            "&": "&amp;",
            "<": "&lt;",
            ">": "&gt;",
            '"': "&quot;"
        }[character])
    );
}


function getNode(id) {

    if (!network || !network.nodes) {
        return null;
    }

    return network.nodes.find(
        node => Number(node.id) === Number(id)
    );
}


/* =========================================================
   ALERT
========================================================= */

function showAlert(message, duration = 5000) {

    const alert = $("#alert");

    if (!alert) {
        console.error(message);
        return;
    }

    alert.textContent = message;
    alert.classList.remove("hidden");

    clearTimeout(alert._timer);

    alert._timer = setTimeout(() => {
        alert.classList.add("hidden");
    }, duration);
}


/* =========================================================
   INITIALIZATION
========================================================= */

async function init() {

    try {

        updateAPIStatus("Connecting...", false);

        network = await api("/api/network");

        updateAPIStatus("Ready", true);

        populateControls();
        drawMap();
        await refreshModels();

    } catch (error) {

        console.error("Initialization error:", error);

        updateAPIStatus("Offline", false);

        showAlert(error.message);
    }
}


/* =========================================================
   API STATUS
========================================================= */

function updateAPIStatus(text, online) {

    const status = $("#apiStatus");

    if (!status) {
        return;
    }

    status.textContent = text;

    if (online) {
        status.classList.remove("offline");
        status.classList.add("online");
    } else {
        status.classList.remove("online");
        status.classList.add("offline");
    }
}


/* =========================================================
   POPULATE CONTROLS
========================================================= */

function populateControls() {

    if (!network || !network.nodes) {
        return;
    }

    const options = network.nodes
        .map(node => `
            <option value="${node.id}">
                ${escapeHTML(node.name)}
            </option>
        `)
        .join("");

    const start = $("#start");
    const destination = $("#destination");

    if (start) {
        start.innerHTML = options;
        start.value = "0";
    }

    if (destination) {
        destination.innerHTML = options;
        destination.value = "8";
    }

    const soc = $("#soc");
    const socLabel = $("#socLabel");

    if (soc && socLabel) {

        socLabel.textContent = `${soc.value}%`;

        soc.oninput = () => {
            socLabel.textContent = `${soc.value}%`;
        };
    }
}


/* =========================================================
   MAP
========================================================= */

function drawMap() {

    const svg = $("#map");

    if (!svg || !network) {
        return;
    }

    svg.innerHTML = "";

    drawRoads(svg);
    drawNodes(svg);
}


/* =========================================================
   DRAW ROADS
========================================================= */

function drawRoads(svg) {

    if (!network.edges) {
        return;
    }

    network.edges.forEach(edge => {

        const source = getNode(edge.source);
        const target = getNode(edge.target);

        if (!source || !target) {
            return;
        }

        svg.insertAdjacentHTML(
            "beforeend",
            `
            <line
                class="road"
                x1="${source.x}"
                y1="${10 - source.y}"
                x2="${target.x}"
                y2="${10 - target.y}"
            />
            `
        );
    });
}


/* =========================================================
   DRAW NODES
========================================================= */

function drawNodes(svg) {

    if (!network.nodes) {
        return;
    }

    network.nodes.forEach(node => {

        const chargingClass =
            node.is_charging_station
                ? "charge"
                : "";

        svg.insertAdjacentHTML(
            "beforeend",
            `
            <g>

                <circle
                    id="n${node.id}"
                    class="node ${chargingClass}"
                    cx="${node.x}"
                    cy="${10 - node.y}"
                    r=".11"
                />

                <text
                    class="node-text"
                    x="${node.x + 0.16}"
                    y="${10 - node.y - 0.13}"
                >
                    ${escapeHTML(node.name)}
                </text>

            </g>
            `
        );
    });
}


/* =========================================================
   DRAW ROUTE
========================================================= */

function drawRoute() {

    drawMap();

    if (
        !result ||
        !Array.isArray(result.route) ||
        result.route.length === 0
    ) {
        return;
    }

    const points = result.route
        .map(id => getNode(id))
        .filter(Boolean);

    if (!points.length) {
        return;
    }

    const routePoints = points
        .map(point =>
            `${point.x},${10 - point.y}`
        )
        .join(" ");

    $("#map").insertAdjacentHTML(
        "beforeend",
        `
        <polyline
            class="route-line"
            points="${routePoints}"
        />
        `
    );

    points.forEach(point => {

        const element = $(`#n${point.id}`);

        if (element) {
            element.classList.add("route-node");
        }
    });

    renderFrame();
}


/* =========================================================
   ROUTE FRAME
========================================================= */

function renderFrame() {

    if (
        !result ||
        !Array.isArray(result.route) ||
        result.route.length === 0
    ) {
        return;
    }

    const route = result.route;

    frame = Math.max(
        0,
        Math.min(frame, route.length - 1)
    );

    document
        .querySelectorAll(".car")
        .forEach(element => element.remove());

    const currentNode = getNode(route[frame]);

    if (!currentNode) {
        return;
    }

    $("#map").insertAdjacentHTML(
        "beforeend",
        `
        <circle
            class="car"
            cx="${currentNode.x}"
            cy="${10 - currentNode.y}"
            r=".16"
        />
        `
    );

    const frameLabel = $("#frameLabel");
    const nodeLabel = $("#nodeLabel");

    if (frameLabel) {
        frameLabel.textContent =
            `Step ${frame + 1} / ${route.length}`;
    }

    if (nodeLabel) {
        nodeLabel.textContent =
            currentNode.name;
    }
}


/* =========================================================
   ANIMATION
========================================================= */

function playRoute() {

    if (!result || !result.route?.length) {
        return;
    }

    stopRoute();

    animationTimer = setInterval(() => {

        if (frame >= result.route.length - 1) {
            stopRoute();
            return;
        }

        frame++;
        renderFrame();

    }, 700);
}


function stopRoute() {

    if (animationTimer) {
        clearInterval(animationTimer);
        animationTimer = null;
    }
}


/* =========================================================
   RUN SIMULATION
========================================================= */

async function run() {

    const runButton = $("#runBtn");

    const body = {
        start_node: Number($("#start").value),
        destination_node: Number($("#destination").value),
        initial_soc: Number($("#soc").value) / 100,
        algorithm: $("#algorithm").value
    };

    if (
        body.start_node === body.destination_node
    ) {
        showAlert(
            "Start and destination cannot be the same."
        );

        return;
    }

    runButton.disabled = true;
    runButton.textContent = "Running...";

    try {

        result = await api(
            "/api/simulation/run",
            {
                method: "POST",
                body: JSON.stringify(body)
            }
        );

        frame = 0;

        updateMetrics();
        drawRoute();
        renderCharts();
        renderEvents();
        updateRouteCaption();

    } catch (error) {

        console.error("Simulation error:", error);

        showAlert(error.message);

    } finally {

        runButton.disabled = false;
        runButton.textContent = "▶ Run Simulation";
    }
}


/* =========================================================
   METRICS
========================================================= */

function updateMetrics() {

    if (!result) {
        return;
    }

    const finalSOC = Number(result.final_soc || 0);

    $("#mSoc").textContent =
        percentage(finalSOC);

    $("#socBar").style.width =
        percentage(finalSOC);

    $("#mDistance").textContent =
        number(result.total_distance);

    $("#mTime").textContent =
        number(result.travel_time);

    $("#mEnergy").textContent =
        number(result.energy_consumed);

    $("#mReward").textContent =
        number(result.total_reward);

    $("#mPenalty").textContent =
        number(result.total_penalty);

    $("#successLabel").textContent =
        result.success
            ? "Destination reached"
            : "Episode ended";
}


/* =========================================================
   ROUTE CAPTION
========================================================= */

function updateRouteCaption() {

    const caption = $("#routeCaption");

    if (!caption || !result) {
        return;
    }

    caption.textContent =
        `${result.algorithm} • ${
            result.success
                ? "Destination reached"
                : "Episode ended"
        }`;
}


/* =========================================================
   CHARTS
========================================================= */

function renderCharts() {

    if (!result) {
        return;
    }

    if (socChart) {
        socChart.destroy();
    }

    if (rewardChart) {
        rewardChart.destroy();
    }

    const socData =
        (result.soc_at_node || [])
            .map(value =>
                Number(value * 100).toFixed(2)
            );

    const rewardData =
        (result.step_log || [])
            .map(step =>
                Number(step.reward || 0).toFixed(2)
            );

    const chartOptions = {

        responsive: true,

        maintainAspectRatio: false,

        plugins: {
            legend: {
                display: false
            }
        },

        scales: {

            x: {
                ticks: {
                    color: "#60758a"
                },

                grid: {
                    color: "#142230"
                }
            },

            y: {
                ticks: {
                    color: "#60758a"
                },

                grid: {
                    color: "#142230"
                }
            }
        }
    };


    /* SOC CHART */

    const socCanvas = $("#socChart");

    if (socCanvas) {

        socChart = new Chart(
            socCanvas,
            {
                type: "line",

                data: {
                    labels: socData.map(
                        (_, index) => index + 1
                    ),

                    datasets: [
                        {
                            data: socData,

                            borderColor:
                                "#10d9a1",

                            backgroundColor:
                                "rgba(16,217,161,.08)",

                            fill: true,

                            tension: 0.35,

                            pointRadius: 3
                        }
                    ]
                },

                options: chartOptions
            }
        );
    }


    /* REWARD CHART */

    const rewardCanvas = $("#rewardChart");

    if (rewardCanvas) {

        rewardChart = new Chart(
            rewardCanvas,
            {
                type: "bar",

                data: {
                    labels: rewardData.map(
                        (_, index) => index + 1
                    ),

                    datasets: [
                        {
                            data: rewardData,

                            backgroundColor:
                                "#4b8cff",

                            borderRadius: 4
                        }
                    ]
                },

                options: chartOptions
            }
        );
    }
}


/* =========================================================
   EVENT LOG
========================================================= */

function renderEvents() {

    const container = $("#events");

    if (!container || !result) {
        return;
    }

    const events =
        result.step_log || [];

    $("#timelineCount").textContent =
        `${events.length} events`;

    container.classList.toggle(
        "empty",
        events.length === 0
    );

    if (!events.length) {

        container.innerHTML =
            "No step telemetry.";

        return;
    }

    container.innerHTML =
        events.map(event => {

            const reward =
                Number(event.reward || 0);

            const soc =
                Number(event.battery_soc || 0);

            return `
                <div class="event">

                    <span class="step">
                        #${event.step}
                    </span>

                    <span class="main">
                        ${escapeHTML(
                            event.action_reason ||
                            event.penalty_reason ||
                            "Environment step"
                        )}
                    </span>

                    <span class="val">
                        ${reward.toFixed(2)}
                        · SOC ${percentage(soc)}
                    </span>

                </div>
            `;

        }).join("");
}


/* =========================================================
   MODEL STATUS
========================================================= */

async function refreshModels() {

    try {

        const models =
            await api("/api/models");

        const status =
            $("#modelStatus");

        if (!status) {
            return;
        }

        status.innerHTML = `
            <div>
                PPO
                ${
                    models.PPO
                        ? "● loaded"
                        : "○ unavailable"
                }
            </div>

            <div>
                DQN
                ${
                    models.DQN
                        ? "● loaded"
                        : "○ unavailable"
                }
            </div>
        `;

    } catch (error) {

        console.warn(
            "Could not refresh models:",
            error
        );
    }
}


/* =========================================================
   ALGORITHM COMPARISON
========================================================= */

async function compare() {

    const body = $("#compareBody");
    const status = $("#compareStatus");

    body.innerHTML = "";
    status.textContent = "Running...";

    const algorithms = [
        "PPO",
        "DQN",
        "ShortestPath",
        "NearestCharger",
        "RuleBased"
    ];

    for (const algorithm of algorithms) {

        try {

            const data = await api(
                "/api/simulation/run",
                {
                    method: "POST",

                    body: JSON.stringify({
                        start_node:
                            Number($("#start").value),

                        destination_node:
                            Number($("#destination").value),

                        initial_soc:
                            Number($("#soc").value) / 100,

                        algorithm
                    })
                }
            );

            body.insertAdjacentHTML(
                "beforeend",
                `
                <tr>

                    <td>
                        <b>
                            ${escapeHTML(algorithm)}
                        </b>
                    </td>

                    <td>
                        ${
                            data.success
                                ? "✓"
                                : "—"
                        }
                    </td>

                    <td>
                        ${number(
                            data.total_distance
                        )} km
                    </td>

                    <td>
                        ${number(
                            data.travel_time
                        )} min
                    </td>

                    <td>
                        ${number(
                            data.energy_consumed
                        )} kWh
                    </td>

                    <td>
                        ₹${number(
                            data.charging_cost
                        )}
                    </td>

                    <td>
                        ${number(
                            data.total_reward
                        )}
                    </td>

                </tr>
                `
            );

        } catch (error) {

            body.insertAdjacentHTML(
                "beforeend",
                `
                <tr>

                    <td>
                        ${escapeHTML(algorithm)}
                    </td>

                    <td colspan="6">
                        ${escapeHTML(
                            error.message
                        )}
                    </td>

                </tr>
                `
            );
        }
    }

    status.textContent = "Complete";
}


/* =========================================================
   TRAINING
========================================================= */

async function train(algorithm) {

    const status =
        $(`#${algorithm.toLowerCase()}TrainStatus`);

    if (status) {
        status.textContent =
            "Starting...";
    }

    try {

        await api(
            "/api/training/start",
            {
                method: "POST",

                body: JSON.stringify({
                    algorithm
                })
            }
        );

        if (status) {
            status.textContent =
                "Running...";
        }

        pollTraining();

    } catch (error) {

        if (status) {
            status.textContent =
                "Failed";
        }

        showAlert(error.message);
    }
}


/* =========================================================
   TRAINING STATUS
========================================================= */

async function pollTraining() {

    try {

        const status =
            await api("/api/training/status");

        for (const algorithm of [
            "PPO",
            "DQN"
        ]) {

            const element =
                $(`#${algorithm.toLowerCase()}TrainStatus`);

            if (!element) {
                continue;
            }

            element.textContent =
                status[algorithm]?.running
                    ? "Running..."
                    : "Ready";
        }


        const logs = [
            status.PPO?.log,
            status.DQN?.log
        ]
            .filter(Boolean)
            .join("\n\n");

        if (logs) {
            $("#trainLog").textContent =
                logs;
        }


        if (
            status.PPO?.running ||
            status.DQN?.running
        ) {

            setTimeout(
                pollTraining,
                2500
            );

        } else {

            await refreshModels();
        }

    } catch (error) {

        console.error(
            "Training status error:",
            error
        );
    }
}


/* =========================================================
   TAB NAVIGATION
========================================================= */

function setupNavigation() {

    document
        .querySelectorAll(".nav")
        .forEach(button => {

            button.addEventListener(
                "click",
                () => {

                    document
                        .querySelectorAll(".nav")
                        .forEach(item =>
                            item.classList.remove(
                                "active"
                            )
                        );

                    button.classList.add(
                        "active"
                    );


                    document
                        .querySelectorAll(".tab")
                        .forEach(tab =>
                            tab.classList.remove(
                                "active"
                            )
                        );


                    const tabId =
                        button.dataset.tab;

                    const target =
                        $(`#${tabId}`);

                    if (target) {
                        target.classList.add(
                            "active"
                        );
                    }
                }
            );
        });
}


/* =========================================================
   BUTTON EVENTS
========================================================= */

function setupButtons() {

    $("#runBtn")?.addEventListener(
        "click",
        run
    );

    $("#compareBtn")?.addEventListener(
        "click",
        compare
    );

    $("#prevBtn")?.addEventListener(
        "click",
        () => {

            stopRoute();

            frame--;

            renderFrame();
        }
    );


    $("#nextBtn")?.addEventListener(
        "click",
        () => {

            stopRoute();

            frame++;

            renderFrame();
        }
    );


    $("#playBtn")?.addEventListener(
        "click",
        playRoute
    );


    document
        .querySelectorAll(".train")
        .forEach(button => {

            button.addEventListener(
                "click",
                () =>
                    train(
                        button.dataset.algo
                    )
            );
        });
}


/* =========================================================
   KEYBOARD CONTROLS
========================================================= */

function setupKeyboardControls() {

    document.addEventListener(
        "keydown",
        event => {

            if (
                event.key === "ArrowRight"
            ) {

                frame++;

                renderFrame();

            } else if (
                event.key === "ArrowLeft"
            ) {

                frame--;

                renderFrame();

            } else if (
                event.code === "Space"
            ) {

                event.preventDefault();

                if (animationTimer) {
                    stopRoute();
                } else {
                    playRoute();
                }
            }
        }
    );
}


/* =========================================================
   WINDOW RESIZE
========================================================= */

window.addEventListener(
    "resize",
    () => {

        if (socChart) {
            socChart.resize();
        }

        if (rewardChart) {
            rewardChart.resize();
        }
    }
);


/* =========================================================
   APPLICATION START
========================================================= */

document.addEventListener(
    "DOMContentLoaded",
    () => {

        setupNavigation();
        setupButtons();
        setupKeyboardControls();

        init();
    }
);