const API = "/api/v1";
const threadId = crypto.randomUUID().slice(0, 8);

const chatEl = document.getElementById("chat");
const chatForm = document.getElementById("chat-form");
const messageInput = document.getElementById("message-input");
const sendButton = document.getElementById("send-button");
const quizPanel = document.getElementById("quiz-panel");
const quizForm = document.getElementById("quiz-form");
const quizProgress = document.getElementById("quiz-progress");
const quizBack = document.getElementById("quiz-back");
const quizNext = document.getElementById("quiz-next");
const threadLabel = document.getElementById("thread-label");

threadLabel.textContent = threadId;

let quizState = null;
let streaming = false;
let toolStatusEl = null;

function clearToolStatus() {
  if (toolStatusEl) {
    toolStatusEl.remove();
    toolStatusEl = null;
  }
}

function renderMarkdown(text) {
  if (window.marked && window.DOMPurify) {
    return DOMPurify.sanitize(marked.parse(text));
  }
  return text.replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;");
}

function makeBubble(text, role) {
  const wrapper = document.createElement("div");
  wrapper.className = `flex ${role === "user" ? "justify-end" : "justify-start"}`;

  const bubble = document.createElement("div");
  if (role === "user") {
    bubble.className =
      "max-w-[85%] whitespace-pre-wrap rounded-2xl rounded-br-md bg-indigo-600 px-4 py-3 text-sm text-white shadow-sm";
    bubble.textContent = text;
  } else {
    bubble.className =
      "prose prose-sm max-w-[85%] rounded-2xl rounded-bl-md bg-white px-4 py-3 text-sm text-slate-700 shadow-sm ring-1 ring-slate-200";
    bubble.innerHTML = renderMarkdown(text);
  }
  wrapper.appendChild(bubble);
  chatEl.appendChild(wrapper);
  chatEl.scrollTop = chatEl.scrollHeight;
  return bubble;
}

function addStatus(text) {
  const el = document.createElement("p");
  el.className = "py-1 text-center text-xs text-slate-400";
  el.textContent = text;
  chatEl.appendChild(el);
  chatEl.scrollTop = chatEl.scrollHeight;
  return el;
}

async function readSSE(response, onEvent) {
  const reader = response.body.getReader();
  const decoder = new TextDecoder();
  let pending = "";

  while (true) {
    const { value, done } = await reader.read();
    if (done) break;
    pending += decoder.decode(value, { stream: true });

    const events = pending.split("\n\n");
    pending = events.pop() || "";

    for (const raw of events) {
      const line = raw.trim();
      if (!line.startsWith("data:")) continue;
      onEvent(JSON.parse(line.slice(5).trim()));
      await new Promise((resolve) => setTimeout(resolve, 0));
    }
  }
}

function createTokenStream(bubble) {
  let buffer = "";
  const pending = [];
  let timer = null;
  let doneResolve = null;

  const render = () => {
    bubble.innerHTML = renderMarkdown(buffer || "…");
    chatEl.scrollTop = chatEl.scrollHeight;
  };

  const drain = () => {
    if (timer) return;
    const step = () => {
      timer = null;
      if (!pending.length) {
        if (doneResolve) {
          doneResolve();
          doneResolve = null;
        }
        return;
      }
      buffer += pending.shift();
      render();
      timer = setTimeout(step, 12);
    };
    step();
  };

  return {
    append(content) {
      for (const chunk of content.match(/\S+\s*|\s+/g) || []) pending.push(chunk);
      drain();
    },
    whenDone() {
      if (!timer && !pending.length) return Promise.resolve();
      return new Promise((resolve) => {
        doneResolve = resolve;
      });
    },
    cancel() {
      clearTimeout(timer);
      timer = null;
      pending.length = 0;
      if (doneResolve) {
        doneResolve();
        doneResolve = null;
      }
    },
  };
}

// ---------- Quiz popup (one question at a time) ----------

function openQuiz(questions) {
  quizState = {
    questions,
    index: 0,
    selections: new Array(questions.length).fill(null),
    confidences: questions.map(() => 70),
  };
  quizPanel.classList.remove("hidden");
  quizPanel.classList.add("flex");
  renderCurrentQuestion();
}

function closeQuiz() {
  quizState = null;
  quizPanel.classList.add("hidden");
  quizPanel.classList.remove("flex");
  quizForm.innerHTML = "";
}

function renderCurrentQuestion() {
  if (!quizState) return;
  const { questions, index, selections, confidences } = quizState;
  const q = questions[index];

  quizProgress.textContent = `Question ${index + 1} of ${questions.length}`;

  quizForm.innerHTML = "";

  const title = document.createElement("p");
  title.className = "text-base font-medium text-slate-800";
  title.textContent = q.question;
  quizForm.appendChild(title);

  const options = document.createElement("div");
  options.className = "flex flex-col gap-2";
  q.choices.forEach((choice, choiceIndex) => {
    const selected = selections[index] === choiceIndex;
    const label = document.createElement("label");
    label.className =
      "flex cursor-pointer items-center gap-2 rounded-lg border px-3 py-2 text-sm transition " +
      (selected
        ? "border-indigo-500 bg-indigo-50 text-indigo-900"
        : "border-slate-200 hover:border-indigo-300 hover:bg-indigo-50");

    const input = document.createElement("input");
    input.type = "radio";
    input.name = "choice";
    input.value = choiceIndex;
    input.checked = selected;
    input.className = "accent-indigo-600";
    input.addEventListener("change", () => {
      quizState.selections[quizState.index] = choiceIndex;
      renderCurrentQuestion();
    });

    const span = document.createElement("span");
    span.textContent = choice;

    label.appendChild(input);
    label.appendChild(span);
    options.appendChild(label);
  });
  quizForm.appendChild(options);

  const confidenceWrap = document.createElement("div");
  confidenceWrap.className =
    "flex items-center gap-3 rounded-lg bg-slate-50 px-3 py-2 text-xs text-slate-500";
  const label = document.createElement("span");
  label.textContent = "Confidence";
  const range = document.createElement("input");
  range.type = "range";
  range.min = "1";
  range.max = "100";
  range.value = confidences[index];
  range.className = "flex-1 accent-indigo-600";
  const value = document.createElement("span");
  value.className = "w-10 text-right font-medium text-indigo-700";
  value.textContent = `${confidences[index]}%`;
  range.addEventListener("input", () => {
    quizState.confidences[quizState.index] = Number(range.value);
    value.textContent = `${range.value}%`;
  });
  confidenceWrap.appendChild(label);
  confidenceWrap.appendChild(range);
  confidenceWrap.appendChild(value);
  quizForm.appendChild(confidenceWrap);

  quizBack.disabled = index === 0;
  const isLast = index === questions.length - 1;
  quizNext.textContent = isLast ? "Submit answers" : "Next";
}

quizBack.addEventListener("click", () => {
  if (!quizState || quizState.index === 0) return;
  quizState.index -= 1;
  renderCurrentQuestion();
});

quizNext.addEventListener("click", async () => {
  if (!quizState) return;
  const { questions, index, selections } = quizState;

  if (selections[index] === null) {
    addStatus(`Please select an answer for question ${index + 1}.`);
    return;
  }

  if (index < questions.length - 1) {
    quizState.index += 1;
    renderCurrentQuestion();
    return;
  }

  const answers = questions.map((q, i) => ({
    question: q.question,
    selected_index: selections[i],
    confidence: quizState.confidences[i],
  }));

  closeQuiz();
  clearToolStatus();
  toolStatusEl = addStatus("⚙️ Grading your answers…");
  const bubble = makeBubble("…", "assistant");
  const stream = createTokenStream(bubble);

  try {
    const response = await fetch(`${API}/chat/quiz/submit/stream`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ thread_id: threadId, answers }),
    });

    if (!response.ok || !response.body) {
      const detail = await response.json().catch(() => ({ detail: response.statusText }));
      throw new Error(detail.detail || "Request failed");
    }

    await readSSE(response, (payload) => {
      if (payload.type === "status") {
        clearToolStatus();
        toolStatusEl = addStatus(`⚙️ ${payload.content}`);
      } else if (payload.type === "token") {
        clearToolStatus();
        stream.append(payload.content);
      } else if (payload.type === "error") {
        clearToolStatus();
        stream.append(`\n\n> Error: ${payload.detail}`);
      }
    });
    await stream.whenDone();
  } catch (error) {
    stream.cancel();
    clearToolStatus();
    bubble.innerHTML = renderMarkdown(`> Error: ${error.message}`);
  }
});

// ---------- Streaming chat ----------

async function sendStream(message) {
  streaming = true;
  sendButton.disabled = true;

  const assistantBubble = makeBubble("…", "assistant");
  let buffer = "";

  const apply = () => {
    assistantBubble.innerHTML = renderMarkdown(buffer || "…");
    chatEl.scrollTop = chatEl.scrollHeight;
  };

  try {
    const response = await fetch(`${API}/chat/stream`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ thread_id: threadId, message }),
    });

    if (!response.ok || !response.body) {
      const detail = await response.json().catch(() => ({ detail: response.statusText }));
      throw new Error(detail.detail || "Request failed");
    }

    await readSSE(response, (payload) => {
      if (payload.type === "tool") {
        clearToolStatus();
        toolStatusEl = addStatus(`⚙️ Agent called tool: ${payload.name}`);
      } else if (payload.type === "token") {
        buffer += payload.content;
        apply();
      } else if (payload.type === "quiz") {
        clearToolStatus();
        if (payload.answer) buffer = payload.answer;
        apply();
        if (payload.questions?.length) openQuiz(payload.questions);
      } else if (payload.type === "done") {
        clearToolStatus();
        buffer = payload.answer || buffer;
        apply();
      } else if (payload.type === "error") {
        clearToolStatus();
        buffer += `\n\n> Error: ${payload.detail}`;
        apply();
      }
    });
  } catch (error) {
    clearToolStatus();
    assistantBubble.innerHTML = renderMarkdown(`> Error: ${error.message}`);
  } finally {
    clearToolStatus();
    streaming = false;
    sendButton.disabled = false;
  }
}

chatForm.addEventListener("submit", async (event) => {
  event.preventDefault();
  if (streaming) return;
  const message = messageInput.value.trim();
  if (!message) return;

  messageInput.value = "";
  messageInput.style.height = "auto";
  makeBubble(message, "user");
  await sendStream(message);
});

messageInput.addEventListener("keydown", (event) => {
  if (event.key === "Enter" && !event.shiftKey) {
    event.preventDefault();
    chatForm.requestSubmit();
  }
});

messageInput.addEventListener("input", () => {
  messageInput.style.height = "auto";
  messageInput.style.height = `${messageInput.scrollHeight}px`;
});
