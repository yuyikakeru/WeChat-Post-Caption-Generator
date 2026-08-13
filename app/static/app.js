/**
 * 朋友圈文案生成 - 前端交互逻辑
 */

(function () {
    "use strict";

    // ============================================
    // DOM 元素引用
    // ============================================
    const uploadArea      = document.getElementById("uploadArea");
    const uploadPlaceholder = document.getElementById("uploadPlaceholder");
    const previewContainer = document.getElementById("previewContainer");
    const previewImage    = document.getElementById("previewImage");
    const removeBtn       = document.getElementById("removeBtn");
    const fileInput       = document.getElementById("fileInput");
    const generateBtn     = document.getElementById("generateBtn");
    const styleSelect     = document.getElementById("styleSelect");
    const promptText      = document.getElementById("promptText");
    const resultSection   = document.getElementById("resultSection");
    const resultText      = document.getElementById("resultText");
    const copyBtn         = document.getElementById("copyBtn");
    const copyText        = document.getElementById("copyText");
    const errorToast      = document.getElementById("errorToast");
    const errorMessage    = document.getElementById("errorMessage");
    const statusText      = document.getElementById("statusText");

    // ============================================
    // 状态
    // ============================================
    let selectedFile = null;

    // ============================================
    // 工具函数
    // ============================================

    /** 格式化文件大小 */
    function formatSize(bytes) {
        if (bytes < 1024)       return bytes + " B";
        if (bytes < 1024 * 1024) return (bytes / 1024).toFixed(1) + " KB";
        return (bytes / (1024 * 1024)).toFixed(1) + " MB";
    }

    /** 显示错误提示（3 秒后自动消失） */
    function showError(msg) {
        errorMessage.textContent = msg;
        errorToast.style.display = "block";
        setTimeout(() => { errorToast.style.display = "none"; }, 4000);
    }

    /** 更新状态栏 */
    function setStatus(msg, color) {
        statusText.textContent = msg;
        statusText.style.color = color || "#9aa0a6";
    }

    /** 切换按钮加载状态 */
    function setLoading(loading) {
        const btnText  = generateBtn.querySelector(".btn-text");
        const btnLoad  = generateBtn.querySelector(".btn-loading");
        btnText.style.display  = loading ? "none" : "inline";
        btnLoad.style.display  = loading ? "inline-flex" : "none";
        generateBtn.disabled   = loading || selectedFile === null;
    }

    /** 切换按钮文字（生成 vs 再生成一张） */
    function updateBtnState(hasResult) {
        if (hasResult) {
            generateBtn.querySelector(".btn-text").textContent = "再生成一张";
        } else {
            generateBtn.querySelector(".btn-text").textContent = "生成文案";
        }
    }

    /** 同步"当前提示词"展示区与所选风格 */
    function updatePrompt() {
        const opt = styleSelect.selectedOptions[0];
        promptText.textContent = opt ? (opt.getAttribute("data-prompt") || "") : "";
    }

    /** 从后端拉取可用风格并渲染选择器 */
    async function loadStyles() {
        try {
            const resp = await fetch("/styles");
            if (!resp.ok) return;
            const styles = await resp.json();
            styleSelect.innerHTML = "";
            for (const s of styles) {
                const opt = document.createElement("option");
                opt.value = s.key;
                opt.textContent = s.label;
                opt.setAttribute("data-prompt", s.prompt);
                styleSelect.appendChild(opt);
            }
            updatePrompt();
        } catch {
            // 拉取失败时保留默认选项，不阻塞主流程
        }
    }

    styleSelect.addEventListener("change", updatePrompt);

    // ============================================
    // 图片上传：点击 / 拖拽 / 粘贴
    // ============================================

    // 点击上传区 → 触发文件选择
    uploadArea.addEventListener("click", () => {
        if (!previewContainer.style.display || previewContainer.style.display === "none") {
            fileInput.click();
        }
    });

    fileInput.addEventListener("change", (e) => {
        handleFile(e.target.files[0]);
    });

    // 拖拽
    uploadArea.addEventListener("dragover", (e) => {
        e.preventDefault();
        uploadArea.classList.add("drag-over");
    });

    uploadArea.addEventListener("dragleave", () => {
        uploadArea.classList.remove("drag-over");
    });

    uploadArea.addEventListener("drop", (e) => {
        e.preventDefault();
        uploadArea.classList.remove("drag-over");
        const file = e.dataTransfer.files[0];
        if (file && file.type.startsWith("image/")) {
            handleFile(file);
        } else {
            showError("请拖入图片文件（JPG / PNG / WEBP）");
        }
    });

    // 粘贴截图（Ctrl+V / Cmd+V）
    document.addEventListener("paste", (e) => {
        const items = e.clipboardData?.items;
        if (!items) return;
        for (const item of items) {
            if (item.type.startsWith("image/")) {
                handleFile(item.getAsFile());
                break;
            }
        }
    });

    /** 处理选中的文件 */
    function handleFile(file) {
        if (!file) return;
        if (!file.type.startsWith("image/")) {
            showError("文件格式不支持，请上传图片（JPG / PNG / WEBP）");
            return;
        }
        if (file.size > 20 * 1024 * 1024) {
            showError("图片太大，请上传小于 20MB 的图片");
            return;
        }

        selectedFile = file;

        const reader = new FileReader();
        reader.onload = (ev) => {
            previewImage.src = ev.target.result;
            uploadPlaceholder.style.display = "none";
            previewContainer.style.display = "flex";
            generateBtn.disabled = false;
            updateBtnState(resultSection.style.display !== "none");
            setStatus(`已选择: ${file.name} (${formatSize(file.size)})`, "#34a853");
        };
        reader.readAsDataURL(file);

        // 隐藏旧结果
        resultSection.style.display = "none";
    }

    // 移除图片
    removeBtn.addEventListener("click", (e) => {
        e.stopPropagation();
        resetUpload();
    });

    function resetUpload() {
        selectedFile = null;
        fileInput.value = "";
        previewImage.src = "";
        previewContainer.style.display = "none";
        uploadPlaceholder.style.display = "flex";
        generateBtn.disabled = true;
        resultSection.style.display = "none";
        updateBtnState(false);
        setStatus("服务就绪");
    }

    // ============================================
    // 核心：调用后端 API 生成文案
    // ============================================

    generateBtn.addEventListener("click", async () => {
        if (!selectedFile) return;

        // 隐藏旧结果，重置状态
        resultSection.style.display = "none";
        setLoading(true);
        setStatus("正在生成文案，请稍候...", "#fbbc04");

        try {
            const formData = new FormData();
            formData.append("file", selectedFile);
            formData.append("style", styleSelect.value);

            const resp = await fetch("/generate", {
                method: "POST",
                body: formData,
            });

            if (!resp.ok) {
                const errData = await resp.json().catch(() => ({}));
                throw new Error(errData.detail || `请求失败 (HTTP ${resp.status})`);
            }

            const data = await resp.json();
            resultText.textContent = data.result;
            resultSection.style.display = "block";
            updateBtnState(true);
            setStatus("生成完成", "#34a853");

        } catch (err) {
            console.error("生成失败:", err);
            showError(err.message || "生成失败，请检查网络或服务状态");
            setStatus("生成失败", "#ea4335");
        } finally {
            setLoading(false);
        }
    });

    // ============================================
    // 复制文案
    // ============================================

    copyBtn.addEventListener("click", async () => {
        const text = resultText.textContent;
        if (!text) return;

        try {
            await navigator.clipboard.writeText(text);
            copyText.textContent = "已复制 ✓";
            copyBtn.classList.add("copied");
            setTimeout(() => {
                copyText.textContent = "复制";
                copyBtn.classList.remove("copied");
            }, 2000);
        } catch {
            // fallback: 选中文字
            const range = document.createRange();
            range.selectNode(resultText);
            window.getSelection().removeAllRanges();
            window.getSelection().addRange(range);
        }
    });

    // ============================================
    // 启动时检查后端健康状态
    // ============================================
    async function checkHealth() {
        try {
            const resp = await fetch("/health");
            if (resp.ok) {
                const data = await resp.json();
                if (data.model_loaded) {
                    setStatus("服务就绪，等待上传图片...");
                } else {
                    setStatus("模型加载中，请稍候...", "#fbbc04");
                }
            }
        } catch {
            setStatus("后端未连接，请确保服务已启动", "#ea4335");
        }
    }

    checkHealth();
    loadStyles();

})();
