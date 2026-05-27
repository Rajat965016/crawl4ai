import { useState, useRef, useEffect } from 'react'
import './App.css'

interface Message {
  id: string;
  role: 'user' | 'assistant';
  content: string;
  sources?: string[];
  isError?: boolean;
}

interface ApiResponse {
  answer: string;
  sources: string[];
}

interface IngestSummary {
  target: string;
  pagesCrawled: number;
  chunksStored: number;
  message?: string;
}

function App() {
  const [messages, setMessages] = useState<Message[]>([
    {
      id: 'welcome',
      role: 'assistant',
      content: "Hello! I am your Crawl4AI RAG assistant. Ask me anything about the crawled documents stored in the system!",
    }
  ]);
  const [input, setInput] = useState('');
  const [isLoading, setIsLoading] = useState(false);

  // Modal & Ingestion States
  const [isModalOpen, setIsModalOpen] = useState(false);
  const [ingestMode, setIngestMode] = useState<'search' | 'url' | 'site'>('url');
  const [searchQuery, setSearchQuery] = useState('');
  const [singleUrl, setSingleUrl] = useState('');

  const [siteUrl, setSiteUrl] = useState('');
  const [maxDepth, setMaxDepth] = useState(2);
  const [maxPages, setMaxPages] = useState(5);
  const [ingestLoading, setIngestLoading] = useState(false);
  const [ingestResult, setIngestResult] = useState<{
    success: boolean;
    summary?: IngestSummary;
    error?: string;
  } | null>(null);

  const messagesEndRef = useRef<HTMLDivElement>(null);

  const scrollToBottom = () => {
    messagesEndRef.current?.scrollIntoView({ behavior: 'smooth' });
  };

  useEffect(() => {
    scrollToBottom();
  }, [messages, isLoading]);

  const handleSend = async (textToSend?: string) => {
    const text = (textToSend || input).trim();
    if (!text) return;

    if (!textToSend) {
      setInput('');
    }

    const userMsgId = Date.now().toString();
    const userMsg: Message = {
      id: userMsgId,
      role: 'user',
      content: text,
    };

    setMessages(prev => [...prev, userMsg]);
    setIsLoading(true);

    try {
      const response = await fetch(`http://localhost:8000/ask?q=${encodeURIComponent(text)}&k=5`);
      if (!response.ok) {
        throw new Error(`Server returned status: ${response.status}`);
      }

      const data: ApiResponse = await response.json();

      setMessages(prev => [...prev, {
        id: (Date.now() + 1).toString(),
        role: 'assistant',
        content: data.answer,
        sources: data.sources,
      }]);
    } catch (err: any) {
      setMessages(prev => [...prev, {
        id: (Date.now() + 1).toString(),
        role: 'assistant',
        content: `Error: ${err.message || 'Failed to fetch response. Please make sure the backend is running.'}`,
        isError: true,
      }]);
    } finally {
      setIsLoading(false);
    }
  };

  const handleIngestSubmit = async (e: React.FormEvent) => {
    e.preventDefault();
    setIngestLoading(true);
    setIngestResult(null);

    let endpoint = '';
    let target = '';

    if (ingestMode === 'search') {
      if (!searchQuery.trim()) return;
      target = `Search Query: "${searchQuery}"`;
      endpoint = `http://localhost:8000/ingest?q=${encodeURIComponent(searchQuery)}`;
    } else if (ingestMode === 'url') {
      if (!singleUrl.trim()) return;
      target = singleUrl;
      endpoint = `http://localhost:8000/ingest_url?url=${encodeURIComponent(singleUrl)}`;
    } else {
      if (!siteUrl.trim()) return;
      target = siteUrl;
      endpoint = `http://localhost:8000/ingest_site?url=${encodeURIComponent(siteUrl)}&max_depth=${maxDepth}&max_pages=${maxPages}`;
    }

    try {
      const response = await fetch(endpoint);
      if (!response.ok) {
        throw new Error(`Server returned status ${response.status}`);
      }

      const data = await response.json();

      const pagesCrawled = data.pages_crawled || 0;
      const chunksStored = data.chunks_stored || 0;
      const extraMsg = data.message || '';

      setIngestResult({
        success: true,
        summary: {
          target,
          pagesCrawled,
          chunksStored,
          message: extraMsg
        }
      });

      // Reset input fields
      setSearchQuery('');
      setSingleUrl('');
      setSiteUrl('');
    } catch (err: any) {
      setIngestResult({
        success: false,
        error: err.message || 'An error occurred during ingestion. Please check the URL/query and backend status.'
      });
    } finally {
      setIngestLoading(false);
    }
  };

  const handleKeyDown = (e: React.KeyboardEvent<HTMLTextAreaElement>) => {
    if (e.key === 'Enter' && !e.shiftKey) {
      e.preventDefault();
      handleSend();
    }
  };

  const quickQuestions = [
    "What is Crawl4AI?",
    "How do we initialize AsyncWebCrawler?",
    "How does Crawl4AI execute parallel crawling?",
  ];

  return (
    <div className="chat-container">
      <header className="chat-header">
        <div className="header-top">
          <div className="logo-section">
            <span className="logo-sparkle">✦</span>
            <h1>Crawl4AI RAG Explorer</h1>
          </div>
          <button
            className="ingest-trigger-btn"
            onClick={() => {
              setIsModalOpen(true);
              setIngestResult(null);
            }}
          >
            📥 Ingest Content
          </button>
        </div>
        <p className="subtitle">Retrieval-Augmented Generation via Groq & ChromaDB</p>
      </header>

      <div className="chat-messages">
        {messages.map((msg) => (
          <div key={msg.id} className={`message-wrapper ${msg.role}`}>
            <div className={`message-bubble ${msg.role} ${msg.isError ? 'error-bubble' : ''}`}>
              <div className="message-content">
                {msg.content}
              </div>

              {msg.sources && msg.sources.length > 0 && (
                <div className="message-sources">
                  <div className="sources-label">Sources:</div>
                  <ul className="sources-list">
                    {msg.sources.map((url, index) => (
                      <li key={index}>
                        <a href={url} target="_blank" rel="noopener noreferrer" className="source-link">
                          {new URL(url).hostname || 'Source'} ↗
                        </a>
                      </li>
                    ))}
                  </ul>
                </div>
              )}
            </div>
          </div>
        ))}

        {isLoading && (
          <div className="message-wrapper assistant">
            <div className="message-bubble assistant loading-bubble">
              <div className="typing-indicator">
                <span></span>
                <span></span>
                <span></span>
              </div>
            </div>
          </div>
        )}
        <div ref={messagesEndRef} />
      </div>

      {messages.length === 1 && !isLoading && (
        <div className="quick-suggestions">
          <div className="suggestion-title">Try asking:</div>
          <div className="suggestion-grid">
            {quickQuestions.map((q, idx) => (
              <button
                key={idx}
                className="suggestion-chip"
                onClick={() => handleSend(q)}
              >
                {q}
              </button>
            ))}
          </div>
        </div>
      )}

      <div className="chat-input-area">
        <div className="input-container">
          <textarea
            value={input}
            onChange={(e) => setInput(e.target.value)}
            onKeyDown={handleKeyDown}
            placeholder="Ask about Crawl4AI, ChromaDB, or your ingested pages..."
            rows={1}
            disabled={isLoading}
          />
          <button
            onClick={() => handleSend()}
            disabled={isLoading || !input.trim()}
            className="send-button"
            aria-label="Send message"
          >
            <svg
              viewBox="0 0 24 24"
              fill="none"
              stroke="currentColor"
              strokeWidth="2.5"
              strokeLinecap="round"
              strokeLinejoin="round"
              className="send-icon"
            >
              <line x1="22" y1="2" x2="11" y2="13"></line>
              <polygon points="22 2 15 22 11 13 2 9 22 2"></polygon>
            </svg>
          </button>
        </div>
        <div className="footer-notice">
          Powered by Llama-3.3-70b-versatile & Crawl4AI RAG Pipeline
        </div>
      </div>

      {/* Ingestion Panel Modal */}
      {isModalOpen && (
        <div className="modal-backdrop">
          <div className="modal-content animate-slide-in">
            <div className="modal-header">
              <h2>📥 Ingest New Content</h2>
              <button className="close-btn" onClick={() => setIsModalOpen(false)}>×</button>
            </div>

            <div className="modal-tabs">
              <button
                type="button"
                className={`tab-btn ${ingestMode === 'url' ? 'active' : ''}`}
                onClick={() => { setIngestMode('url'); setIngestResult(null); }}
                disabled={ingestLoading}
              >
                Single Page
              </button>
              <button
                type="button"
                className={`tab-btn ${ingestMode === 'site' ? 'active' : ''}`}
                onClick={() => { setIngestMode('site'); setIngestResult(null); }}
                disabled={ingestLoading}
              >
                Full Site
              </button>
            </div>

            <form onSubmit={handleIngestSubmit} className="ingest-form">


              {ingestMode === 'url' && (
                <div className="form-group">
                  <label htmlFor="singleUrl">Page URL</label>
                  <input
                    type="url"
                    id="singleUrl"
                    placeholder="https://example.com/some-page"
                    value={singleUrl}
                    onChange={(e) => setSingleUrl(e.target.value)}
                    required
                    disabled={ingestLoading}
                  />
                  <small className="form-help">Directly crawls a single page and indexes its contents into the vector store.</small>
                </div>
              )}

              {ingestMode === 'site' && (
                <div className="form-group">
                  <label htmlFor="siteUrl">Site Seed URL</label>
                  <input
                    type="url"
                    id="siteUrl"
                    placeholder="https://example.com/"
                    value={siteUrl}
                    onChange={(e) => setSiteUrl(e.target.value)}
                    required
                    disabled={ingestLoading}
                  />

                  <div className="form-row">
                    <div className="form-col">
                      <label htmlFor="maxDepth">Max Depth</label>
                      <input
                        type="number"
                        id="maxDepth"
                        min="1"
                        max="5"
                        value={maxDepth}
                        onChange={(e) => setMaxDepth(parseInt(e.target.value) || 2)}
                        required
                        disabled={ingestLoading}
                      />
                    </div>
                    <div className="form-col">
                      <label htmlFor="maxPages">Max Pages</label>
                      <input
                        type="number"
                        id="maxPages"
                        min="1"
                        max="200"
                        value={maxPages}
                        onChange={(e) => setMaxPages(parseInt(e.target.value) || 5)}
                        required
                        disabled={ingestLoading}
                      />
                    </div>
                  </div>
                  <small className="form-help">Deep recursive crawl staying strictly on the same domain via BFSDeepCrawlStrategy.</small>
                </div>
              )}

              {ingestResult && (
                <div className={`ingest-status-card ${ingestResult.success ? 'success' : 'error'}`}>
                  {ingestResult.success ? (
                    <div>
                      <div className="status-title">🎉 Ingested Successfully!</div>
                      <div className="status-details">
                        <p><strong>Target:</strong> {ingestResult.summary?.target}</p>
                        <p><strong>Pages Crawled:</strong> {ingestResult.summary?.pagesCrawled}</p>
                        <p><strong>Chunks Stored:</strong> {ingestResult.summary?.chunksStored}</p>
                        {ingestResult.summary?.message && <p><strong>Note:</strong> {ingestResult.summary?.message}</p>}
                      </div>
                      <div className="status-note">💡 You can now close this panel and query about it in the chat!</div>
                    </div>
                  ) : (
                    <div>
                      <div className="status-title">❌ Ingestion Failed</div>
                      <p className="status-error">{ingestResult.error}</p>
                    </div>
                  )}
                </div>
              )}

              <div className="modal-actions">
                <button
                  type="button"
                  className="btn-secondary"
                  onClick={() => setIsModalOpen(false)}
                  disabled={ingestLoading}
                >
                  Close
                </button>
                <button
                  type="submit"
                  className="btn-primary"
                  disabled={ingestLoading}
                >
                  {ingestLoading ? (
                    <div className="loading-btn-content">
                      <span className="spinner"></span>
                      <span>Ingesting...</span>
                    </div>
                  ) : (
                    'Ingest Content'
                  )}
                </button>
              </div>

              {ingestLoading && (
                <div className="loading-notice animate-pulse">
                  ⏳ Crawling and storing... this can take a few minutes for full sites.
                </div>
              )}
            </form>
          </div>
        </div>
      )}
    </div>
  )
}

export default App
