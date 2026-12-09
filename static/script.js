const uploadForm = document.getElementById("upload-form");
const fileInput = document.getElementById("file");
const dropzone = document.getElementById("dropzone");
const message = document.getElementById("message");
const result = document.getElementById("result");
const submitButton = document.getElementById("submit-button");
const historyBody = document.getElementById("history-body");
const emptyState = document.getElementById("empty-state");

const allowedExtensions = new Set(["jpg", "jpeg", "png", "mp4", "avi", "mov"]);
const maxFileSize = 100 * 1024 * 1024;

function setMessage(text, isError = false) {
    message.textContent = text;
    message.classList.toggle("error", isError);
}

function isSupportedFile(file) {
    const extension = file.name.split(".").pop()?.toLowerCase();
    return allowedExtensions.has(extension);
}

function showSelectedFile(file) {
    document.getElementById("file-name").replaceChildren(
        document.createTextNode(file.name)
    );
    document.getElementById("file-help").textContent =
        `${file.type.startsWith("video/") ? "Video" : "Image"} · ${(file.size / (1024 * 1024)).toFixed(2)} MB`;
    result.classList.add("hidden");
    setMessage("");
}

function validateFile(file) {
    if (!isSupportedFile(file)) {
        setMessage("Choose a JPG, PNG, MP4, AVI, or MOV file.", true);
        return false;
    }

    if (file.size > maxFileSize) {
        setMessage("This file is larger than the 100 MB limit.", true);
        return false;
    }

    return true;
}

fileInput.addEventListener("change", () => {
    const file = fileInput.files[0];
    if (file && validateFile(file)) {
        showSelectedFile(file);
    }
});

for (const eventName of ["dragenter", "dragover"]) {
    dropzone.addEventListener(eventName, (event) => {
        event.preventDefault();
        dropzone.classList.add("drag-over");
    });
}

for (const eventName of ["dragleave", "drop"]) {
    dropzone.addEventListener(eventName, (event) => {
        event.preventDefault();
        dropzone.classList.remove("drag-over");
    });
}

dropzone.addEventListener("drop", (event) => {
    const [file] = event.dataTransfer.files;
    if (!file || !validateFile(file)) {
        return;
    }

    const transfer = new DataTransfer();
    transfer.items.add(file);
    fileInput.files = transfer.files;
    showSelectedFile(file);
});

uploadForm.addEventListener("submit", async (event) => {
    event.preventDefault();

    const file = fileInput.files[0];
    if (!file) {
        setMessage("Choose a file before starting the screening.", true);
        return;
    }
    if (!validateFile(file)) {
        return;
    }

    const formData = new FormData();
    formData.append("file", file);

    submitButton.disabled = true;
    submitButton.querySelector("svg").classList.add("loading-icon");
    setMessage("Analyzing media… this may take a moment.");
    result.classList.add("hidden");

    try {
        const response = await fetch("/api/predict", {
            method: "POST",
            body: formData
        });
        const data = await response.json();

        if (!response.ok) {
            throw new Error(data.error || "Screening failed. Please try again.");
        }

        document.getElementById("disease").textContent = data.disease;
        document.getElementById("confidence").textContent = `${data.confidence}%`;
        result.classList.toggle("is-alert", data.disease !== "Healthy");
        result.classList.remove("hidden");
        setMessage("Screening complete. Your result has been saved.");
        await loadHistory();
    } catch (error) {
        setMessage(error.message || "Screening failed. Please try again.", true);
    } finally {
        submitButton.disabled = false;
        submitButton.querySelector("svg").classList.remove("loading-icon");
    }
});

function formatDate(value) {
    const date = new Date(value);
    if (Number.isNaN(date.getTime())) {
        return value || "—";
    }

    return new Intl.DateTimeFormat(undefined, {
        month: "short",
        day: "numeric",
        year: "numeric"
    }).format(date);
}

function createFileCell(filename) {
    const cell = document.createElement("td");
    const wrapper = document.createElement("span");
    const icon = document.createElement("span");
    const name = document.createElement("span");

    wrapper.className = "file-cell";
    icon.className = "file-icon";
    icon.setAttribute("aria-hidden", "true");
    icon.innerHTML = '<svg viewBox="0 0 20 20"><path d="M5 2.5h6l4 4V17a1 1 0 0 1-1 1H5a1 1 0 0 1-1-1V3.5a1 1 0 0 1 1-1Z"/><path d="M11 2.5v4h4"/></svg>';
    name.textContent = filename;
    wrapper.append(icon, name);
    cell.append(wrapper);
    return cell;
}

function renderRecord(record) {
    const row = document.createElement("tr");
    row.append(createFileCell(record.filename));

    const type = document.createElement("td");
    const typeLabel = document.createElement("span");
    typeLabel.className = "type-label";
    typeLabel.textContent = record.media_type;
    type.append(typeLabel);
    row.append(type);

    const disease = document.createElement("td");
    const badge = document.createElement("span");
    badge.className = `disease-badge${record.disease === "Healthy" ? "" : " alert"}`;
    badge.textContent = record.disease;
    disease.append(badge);
    row.append(disease);

    const confidence = document.createElement("td");
    confidence.className = "confidence-cell";
    confidence.textContent = `${record.confidence}%`;
    row.append(confidence);

    const date = document.createElement("td");
    date.textContent = formatDate(record.created_at);
    row.append(date);
    return row;
}

async function loadHistory() {
    try {
        const response = await fetch("/api/history");
        const data = await response.json();
        if (!response.ok || !Array.isArray(data.records)) {
            throw new Error(data.error || "Unable to load screening history.");
        }

        const records = data.records;
        historyBody.replaceChildren(...records.map(renderRecord));
        emptyState.hidden = records.length > 0;
        document.getElementById("total-count").textContent = records.length;
        document.getElementById("healthy-count").textContent =
            records.filter((record) => record.disease === "Healthy").length;
        document.getElementById("record-count").textContent =
            `${records.length} ${records.length === 1 ? "record" : "records"}`;
        document.getElementById("last-screening").textContent =
            records.length ? formatDate(records[0].created_at) : "—";
    } catch (error) {
        setMessage(error.message || "Unable to load screening history.", true);
    }
}

loadHistory();
