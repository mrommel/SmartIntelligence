function getCookie(name) {
    return document.cookie
        .split('; ')
        .find(row => row.startsWith(name + '='))
        ?.split('=')[1];
}

// Setup jQuery to include CSRF token in all AJAX requests
$.ajaxSetup({
    beforeSend: function (xhr, settings) {
        if (!(/^GET|HEAD|OPTIONS|TRACE$/i.test(settings.type))) {
            xhr.setRequestHeader("X-CSRFToken", getCookie("csrftoken"));
        }
    }
});

$(document).ready(function () {
    const $chatContainer = $("#chat-container");

    $("#input-form").submit(function (e) {
        e.preventDefault();
        const userInput = $("#user-input").val().trim();
        const modelName = $("#model-selector").val();

        if (!userInput) return;
        $("#user-input").val("");

        addMessage("user", userInput);
        const aiBubble = addMessage("ai", "");

        waitForModelThenChat(modelName, userInput, aiBubble.find(".bubble"));
    });

    function addMessage(role, text) {
        const message = $(`
          <div class="message ${role}-message">
            <div class="bubble">${$("<div>").text(text).html()}</div>
          </div>
        `);
        $chatContainer.append(message);
        $chatContainer.scrollTop($chatContainer[0].scrollHeight);
        return message;
    }

    function waitForModelThenChat(modelName, userInput, aiTextEl) {
        const modelSelectEndpoint = "/chat/model-select";
        let popupTimer = setTimeout(() => {
            showStatusPopup("Preparing model. This may take a few seconds...");
        }, 1000);
        $.ajax({
            url: modelSelectEndpoint,
            method: "GET",
            data: {model_name: modelName},
            complete: function (xhr) {
                clearTimeout(popupTimer);
                removeStatusPopup();
                if (xhr.status === 200) {
                    streamChat(modelName, userInput, aiTextEl);
                } else if (xhr.status === 503) {
                    showStatusPopup("Downloading model. This may take several minutes...");
                    const retryAfter = parseInt(xhr.getResponseHeader("Retry-After")) || 5;
                    setTimeout(() => {
                        waitForModelThenChat(modelName, userInput, aiTextEl)
                    }, retryAfter * 1000);
                } else {
                    aiTextEl.text("⚠️ Unexpected error in model selection.");
                }
            }
        });
    }

    function streamChat(modelName, userInput, aiTextEl) {
        const chatEndpoint = "/chat/chat-stream";
        const xhr = new XMLHttpRequest();
        xhr.open("POST", chatEndpoint, true);
        xhr.setRequestHeader("Content-Type", "application/x-www-form-urlencoded");
        xhr.setRequestHeader("X-CSRFToken", getCookie("csrftoken"));

        let lastLength = 0;
        xhr.onprogress = function () {
            const chunk = xhr.responseText.substring(lastLength);
            lastLength = xhr.responseText.length;
            aiTextEl.append(document.createTextNode(chunk));
            $chatContainer.scrollTop($chatContainer[0].scrollHeight);
        };

        xhr.onload = function () {
            if (xhr.status !== 200) {
                aiTextEl.text("⚠️ Error: " + xhr.status);
            }
        };

        const params = new URLSearchParams();
        params.append("user_input", userInput);
        params.append("model_name", modelName);
        xhr.send(params.toString());
    }

    function showStatusPopup(text) {
        if (!$("#status-popup").length) {
            $("body").append(`
            <div id="status-overlay"></div>
            <div id="status-popup">
              <div class="spinner"></div>
              <span class="popup-text">${text}</span>
            </div>
          `);
        } else {
            $(".popup-text").text(text);
        }
    }

    function removeStatusPopup() {
        $("#status-popup").remove();
        $("#status-overlay").remove();
    }

    $("#upload-form").submit(function (e) {
        e.preventDefault();
        // const uploadInput = $("#upload-input").val().trim();

        const formData = new FormData(this);

        $.ajax({
            url: '/chat/upload-file',
            type: 'POST',
            enctype: 'multipart/form-data',
            data: formData,
            success: function (data) {
                console.log(data);
            },
            cache: false,
            contentType: false,
            processData: false
        });
    });

    $("#images-form").submit(function (e) {
        e.preventDefault();
        const formData = new FormData(this);

        $.ajax({
            url: '/chat/search-images',
            type: 'POST',
            enctype: 'multipart/form-data',
            data: formData,
            success: function (data) {
                console.log(data);
            },
            cache: false,
            contentType: false,
            processData: false
        });
    });
});

function contextClearPopup(message, isSuccess) {
    if (!$("#context-clear-popup").length) {
        $("body").append(`<div id='context-clear-popup'></div>`);
    }
    const popup = $('#context-clear-popup');
    popup.text(message);
    popup.css('background-color', isSuccess ? '#28a745' : '#dc3545');
    popup.fadeIn(200);

    setTimeout(() => {
        popup.fadeOut(400);
    }, 1000);
}

$(document).ready(function () {
    $("#context-clear-button").click(function (e) {
        const contextClearEndpoint = "/chat/clear-context";
        $.ajax({
            url: contextClearEndpoint,
            type: 'POST',
            success: function (response) {
                contextClearPopup('Context cleared.', true);
            },
            error: function (xhr) {
                contextClearPopup('Error clearing context.', false);
            }
        });
    });

    $("#goto-upload-button").click(function (e) {
        // move to upload page
        console.log('Upload button clicked');
        window.location.href = '/chat/upload';
    });
});