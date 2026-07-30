#include "mlx_engine/server/web_ui.h"

namespace mlx_engine {

std::string WebUI::get_html() {
    return R"HTML(
<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>AIEF Engine Chat</title>
    <script src="https://cdn.tailwindcss.com"></script>
    <style>
        @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');
        body { font-family: 'Inter', sans-serif; }
        .scrollbar-hide::-webkit-scrollbar { display: none; }
        .scrollbar-hide { -ms-overflow-style: none; scrollbar-width: none; }
        .message-bubble { max-width: 85%; word-wrap: break-word; }
        .typing-indicator span {
            animation: blink 1.4s infinite both;
            display: inline-block;
            width: 8px;
            height: 8px;
            background: #9ca3af;
            border-radius: 50%;
            margin: 0 2px;
        }
        .typing-indicator span:nth-child(2) { animation-delay: 0.2s; }
        .typing-indicator span:nth-child(3) { animation-delay: 0.4s; }
        @keyframes blink {
            0%, 80%, 100% { opacity: 0; }
            40% { opacity: 1; }
        }
        .fade-in { animation: fadeIn 0.3s ease-in; }
        @keyframes fadeIn { from { opacity: 0; transform: translateY(10px); } to { opacity: 1; transform: translateY(0); } }
    </style>
</head>
<body class="bg-gray-950 text-gray-100 h-screen flex flex-col overflow-hidden">
    <!-- Header -->
    <header class="bg-gray-900 border-b border-gray-800 px-6 py-4 flex justify-between items-center shadow-lg">
        <div class="flex items-center gap-3">
            <div class="w-10 h-10 bg-gradient-to-br from-blue-500 to-purple-600 rounded-lg flex items-center justify-center">
                <svg class="w-6 h-6 text-white" fill="none" stroke="currentColor" viewBox="0 0 24 24">
                    <path stroke-linecap="round" stroke-linejoin="round" stroke-width="2" d="M9.75 17L9 20l-1 1h8l-1-1-.75-3M3 13h18M5 17h14a2 2 0 002-2V5a2 2 0 00-2-2H5a2 2 0 00-2 2v10a2 2 0 002 2z"></path>
                </svg>
            </div>
            <div>
                <h1 class="text-xl font-bold text-white">AIEF Engine Chat</h1>
                <p class="text-xs text-gray-400">Local LLM Inference Server</p>
            </div>
        </div>
        <div class="flex items-center gap-3">
            <span id="model-status" class="text-xs bg-green-900/50 text-green-400 px-3 py-1.5 rounded-full border border-green-800 flex items-center gap-2">
                <span class="w-2 h-2 bg-green-400 rounded-full animate-pulse"></span>
                Connected
            </span>
            <button id="clear-btn" class="text-gray-400 hover:text-red-400 transition p-2 rounded-lg hover:bg-gray-800" title="Clear conversation">
                <svg class="w-5 h-5" fill="none" stroke="currentColor" viewBox="0 0 24 24">
                    <path stroke-linecap="round" stroke-linejoin="round" stroke-width="2" d="M19 7l-.867 12.142A2 2 0 0116.138 21H7.862a2 2 0 01-1.995-1.858L5 7m5 4v6m4-6v6m1-10V4a1 1 0 00-1-1h-4a1 1 0 00-1 1v3M4 7h16"></path>
                </svg>
            </button>
        </div>
    </header>

    <!-- Main Content -->
    <div class="flex flex-1 overflow-hidden">
        <!-- Chat Area -->
        <div class="flex-1 flex flex-col">
            <div id="chat-box" class="flex-1 overflow-y-auto p-6 space-y-6 scrollbar-hide">
                <!-- Welcome Message -->
                <div class="fade-in flex gap-4">
                    <div class="w-10 h-10 bg-gradient-to-br from-blue-500 to-purple-600 rounded-full flex-shrink-0 flex items-center justify-center">
                        <svg class="w-6 h-6 text-white" fill="none" stroke="currentColor" viewBox="0 0 24 24">
                            <path stroke-linecap="round" stroke-linejoin="round" stroke-width="2" d="M13 10V3L4 14h7v7l9-11h-7z"></path>
                        </svg>
                    </div>
                    <div class="message-bubble bg-gray-900 border border-gray-800 rounded-2xl rounded-tl-sm p-4">
                        <p class="text-gray-200 leading-relaxed">
                            Hello! I'm powered by the <strong>AIEF Engine</strong> — a high-performance local LLM inference server.<br><br>
                            How can I help you today?
                        </p>
                    </div>
                </div>
            </div>

            <!-- Input Area -->
            <div class="bg-gray-900 border-t border-gray-800 p-4">
                <div class="max-w-4xl mx-auto flex gap-3">
                    <textarea 
                        id="user-input" 
                        rows="2" 
                        class="flex-1 bg-gray-800 border border-gray-700 rounded-xl p-4 text-gray-100 placeholder-gray-500 focus:outline-none focus:border-blue-500 focus:ring-1 focus:ring-blue-500 resize-none transition"
                        placeholder="Type your message... (Enter to send, Shift+Enter for newline)"
                    ></textarea>
                    <button 
                        id="send-btn" 
                        class="bg-blue-600 hover:bg-blue-500 disabled:bg-gray-700 disabled:cursor-not-allowed px-6 py-4 rounded-xl font-semibold transition flex items-center gap-2"
                    >
                        <svg class="w-5 h-5" fill="none" stroke="currentColor" viewBox="0 0 24 24">
                            <path stroke-linecap="round" stroke-linejoin="round" stroke-width="2" d="M12 19l9 2-9-18-9 18 9-2zm0 0v-8"></path>
                        </svg>
                        <span>Send</span>
                    </button>
                </div>
                <p class="text-center text-xs text-gray-600 mt-3">AIEF Engine v0.9.0 | Local inference • No data leaves your machine</p>
            </div>
        </div>

        <!-- Sidebar / Settings -->
        <aside class="w-80 bg-gray-900 border-l border-gray-800 p-5 flex flex-col gap-5 overflow-y-auto scrollbar-hide">
            <div>
                <h2 class="font-semibold text-lg text-white mb-4 flex items-center gap-2">
                    <svg class="w-5 h-5 text-gray-400" fill="none" stroke="currentColor" viewBox="0 0 24 24">
                        <path stroke-linecap="round" stroke-linejoin="round" stroke-width="2" d="M10.325 4.317c.426-1.756 2.924-1.756 3.35 0a1.724 1.724 0 002.573 1.066c1.543-.94 3.31.826 2.37 2.37a1.724 1.724 0 001.065 2.572c1.756.426 1.756 2.924 0 3.35a1.724 1.724 0 00-1.066 2.573c.94 1.543-.826 3.31-2.37 2.37a1.724 1.724 0 00-2.572 1.065c-.426 1.756-2.924 1.756-3.35 0a1.724 1.724 0 00-2.573-1.066c-1.543.94-3.31-.826-2.37-2.37a1.724 1.724 0 00-1.065-2.572c-1.756-.426-1.756-2.924 0-3.35a1.724 1.724 0 001.066-2.573c-.94-1.543.826-3.31 2.37-2.37.996.608 2.296.07 2.572-1.065z"></path>
                        <path stroke-linecap="round" stroke-linejoin="round" stroke-width="2" d="M15 12a3 3 0 11-6 0 3 3 0 016 0z"></path>
                    </svg>
                    Settings
                </h2>
                
                <div class="space-y-4">
                    <div>
                        <label class="text-sm text-gray-400 mb-2 block flex justify-between">
                            <span>Temperature</span>
                            <span id="temp-value" class="text-blue-400 font-mono">0.7</span>
                        </label>
                        <input 
                            id="temp-range" 
                            type="range" 
                            min="0" 
                            max="2" 
                            step="0.1" 
                            value="0.7" 
                            class="w-full h-2 bg-gray-700 rounded-lg appearance-none cursor-pointer accent-blue-500"
                        >
                        <div class="flex justify-between text-xs text-gray-600 mt-1">
                            <span>Precise</span>
                            <span>Creative</span>
                        </div>
                    </div>

                    <div>
                        <label class="text-sm text-gray-400 mb-2 block">Max Tokens</label>
                        <input 
                            id="max-tokens" 
                            type="number" 
                            value="512" 
                            min="1" 
                            max="4096"
                            class="w-full bg-gray-800 border border-gray-700 rounded-lg px-3 py-2 text-gray-100 focus:outline-none focus:border-blue-500 transition"
                        >
                    </div>

                    <div>
                        <label class="text-sm text-gray-400 mb-2 block">Top-P</label>
                        <input 
                            id="top-p" 
                            type="number" 
                            value="0.95" 
                            min="0" 
                            max="1" 
                            step="0.05"
                            class="w-full bg-gray-800 border border-gray-700 rounded-lg px-3 py-2 text-gray-100 focus:outline-none focus:border-blue-500 transition"
                        >
                    </div>

                    <div>
                        <label class="text-sm text-gray-400 mb-2 block">Top-K</label>
                        <input 
                            id="top-k" 
                            type="number" 
                            value="40" 
                            min="1" 
                            max="1000"
                            class="w-full bg-gray-800 border border-gray-700 rounded-lg px-3 py-2 text-gray-100 focus:outline-none focus:border-blue-500 transition"
                        >
                    </div>
                </div>
            </div>

            <div class="pt-4 border-t border-gray-800">
                <h3 class="font-medium text-gray-300 mb-3 text-sm">API Info</h3>
                <div class="space-y-2 text-xs text-gray-500">
                    <div class="flex justify-between">
                        <span>Endpoint:</span>
                        <span class="font-mono text-gray-400">/v1/chat/completions</span>
                    </div>
                    <div class="flex justify-between">
                        <span>Protocol:</span>
                        <span class="text-gray-400">OpenAI Compatible</span>
                    </div>
                    <div class="flex justify-between">
                        <span>Backend:</span>
                        <span class="text-gray-400">MLX / CUDA</span>
                    </div>
                </div>
            </div>
        </aside>
    </div>

    <script>
        const chatBox = document.getElementById('chat-box');
        const userInput = document.getElementById('user-input');
        const sendBtn = document.getElementById('send-btn');
        const clearBtn = document.getElementById('clear-btn');
        const tempRange = document.getElementById('temp-range');
        const tempValue = document.getElementById('temp-value');
        const maxTokensInput = document.getElementById('max-tokens');
        const topPInput = document.getElementById('top-p');
        const topKInput = document.getElementById('top-k');

        let isGenerating = false;

        // Update temperature display
        tempRange.addEventListener('input', (e) => {
            tempValue.textContent = e.target.value;
        });

        // Auto-resize textarea
        userInput.addEventListener('input', () => {
            userInput.style.height = 'auto';
            userInput.style.height = Math.min(userInput.scrollHeight, 200) + 'px';
        });

        // Send message function
        async function sendMessage() {
            const text = userInput.value.trim();
            if (!text || isGenerating) return;

            // Add user message
            addMessage('user', text);
            userInput.value = '';
            userInput.style.height = 'auto';

            // Set loading state
            isGenerating = true;
            sendBtn.disabled = true;
            sendBtn.innerHTML = '<div class="typing-indicator"><span></span><span></span><span></span></div>';

            // Add typing indicator
            const typingDiv = addMessage('assistant', '', true);

            try {
                const response = await fetch('/v1/chat/completions', {
                    method: 'POST',
                    headers: { 'Content-Type': 'application/json' },
                    body: JSON.stringify({
                        model: 'local-model',
                        messages: [
                            ...Array.from(chatBox.querySelectorAll('.message-bubble')).slice(-10).map(el => {
                                const role = el.classList.contains('bg-blue-600') ? 'user' : 'assistant';
                                return { role, content: el.textContent.trim() };
                            })
                        ],
                        temperature: parseFloat(tempRange.value),
                        max_tokens: parseInt(maxTokensInput.value),
                        top_p: parseFloat(topPInput.value),
                        top_k: parseInt(topKInput.value),
                        stream: false
                    })
                });

                if (!response.ok) {
                    throw new Error(`HTTP ${response.status}: ${response.statusText}`);
                }

                const data = await response.json();
                
                // Remove typing indicator
                typingDiv.remove();

                if (data.choices && data.choices.length > 0) {
                    const content = data.choices[0].message?.content || data.choices[0].text || 'No response';
                    addMessage('assistant', content);
                } else {
                    addMessage('assistant', 'Sorry, I didn\'t receive a valid response.');
                }

            } catch (error) {
                typingDiv.remove();
                addMessage('assistant', `Error: ${error.message}. Please make sure the server is running.`);
            } finally {
                isGenerating = false;
                sendBtn.disabled = false;
                sendBtn.innerHTML = '<svg class="w-5 h-5" fill="none" stroke="currentColor" viewBox="0 0 24 24"><path stroke-linecap="round" stroke-linejoin="round" stroke-width="2" d="M12 19l9 2-9-18-9 18 9-2zm0 0v-8"></path></svg><span>Send</span>';
                userInput.focus();
            }
        }

        // Add message to chat
        function addMessage(role, content, isTyping = false) {
            const div = document.createElement('div');
            div.className = `fade-in flex gap-4 ${role === 'user' ? 'flex-row-reverse' : ''}`;
            
            const avatar = role === 'user' 
                ? `<div class="w-10 h-10 bg-gray-700 rounded-full flex-shrink-0 flex items-center justify-center">
                     <svg class="w-6 h-6 text-gray-300" fill="none" stroke="currentColor" viewBox="0 0 24 24">
                         <path stroke-linecap="round" stroke-linejoin="round" stroke-width="2" d="M16 7a4 4 0 11-8 0 4 4 0 018 0zM12 14a7 7 0 00-7 7h14a7 7 0 00-7-7z"></path>
                     </svg>
                   </div>`
                : `<div class="w-10 h-10 bg-gradient-to-br from-blue-500 to-purple-600 rounded-full flex-shrink-0 flex items-center justify-center">
                     <svg class="w-6 h-6 text-white" fill="none" stroke="currentColor" viewBox="0 0 24 24">
                         <path stroke-linecap="round" stroke-linejoin="round" stroke-width="2" d="M13 10V3L4 14h7v7l9-11h-7z"></path>
                     </svg>
                   </div>`;

            const bubbleClass = role === 'user'
                ? 'bg-blue-600 border border-blue-500 rounded-2xl rounded-tr-sm'
                : 'bg-gray-900 border border-gray-800 rounded-2xl rounded-tl-sm';

            const messageClass = isTyping ? 'typing-indicator' : '';
            const messageContent = isTyping ? '<span></span><span></span><span></span>' : escapeHtml(content);

            div.innerHTML = `
                ${avatar}
                <div class="message-bubble ${bubbleClass} p-4 ${messageClass}">
                    ${messageContent}
                </div>
            `;

            chatBox.appendChild(div);
            chatBox.scrollTop = chatBox.scrollHeight;
            return div;
        }

        // Escape HTML to prevent XSS
        function escapeHtml(text) {
            const div = document.createElement('div');
            div.textContent = text;
            return div.innerHTML;
        }

        // Event listeners
        sendBtn.addEventListener('click', sendMessage);
        
        userInput.addEventListener('keydown', (e) => {
            if (e.key === 'Enter' && !e.shiftKey) {
                e.preventDefault();
                sendMessage();
            }
        });

        clearBtn.addEventListener('click', () => {
            if (confirm('Clear all messages?')) {
                chatBox.innerHTML = `
                    <div class="fade-in flex gap-4">
                        <div class="w-10 h-10 bg-gradient-to-br from-blue-500 to-purple-600 rounded-full flex-shrink-0 flex items-center justify-center">
                            <svg class="w-6 h-6 text-white" fill="none" stroke="currentColor" viewBox="0 0 24 24">
                                <path stroke-linecap="round" stroke-linejoin="round" stroke-width="2" d="M13 10V3L4 14h7v7l9-11h-7z"></path>
                            </svg>
                        </div>
                        <div class="message-bubble bg-gray-900 border border-gray-800 rounded-2xl rounded-tl-sm p-4">
                            <p class="text-gray-200 leading-relaxed">Conversation cleared. How can I help you?</p>
                        </div>
                    </div>
                `;
            }
        });

        // Focus input on load
        userInput.focus();
    </script>
</body>
</html>
)HTML";
}

} // namespace mlx_engine
