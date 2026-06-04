import { useState, useEffect, useRef } from 'react';
import { 
  Send, Database, Cpu, Compass, BookOpen, 
  Terminal, Trash2, CheckCircle, HelpCircle, 
  User, RefreshCw, X, Shield, ArrowRight, Book
} from 'lucide-react';
import './App.css';

const BACKEND_URL = "http://localhost:8000";
const WS_URL = "ws://localhost:8000";

function App() {
  // Connection states
  const [wsStatus, setWsStatus] = useState("disconnected"); // disconnected, connecting, connected
  const [serverOnline, setServerOnline] = useState(false);

  // Ingestion states
  const [ingestText, setIngestText] = useState("");
  const [ingestDir, setIngestDir] = useState("");
  const [documents, setDocuments] = useState([]);
  const [totalChunks, setTotalChunks] = useState(0);
  const [ingestLoading, setIngestLoading] = useState(false);
  const [ingestSuccess, setIngestSuccess] = useState("");

  // Chat playground states
  const [query, setQuery] = useState("");
  const [isLoading, setIsLoading] = useState(false);
  const [selectedModel, setSelectedModel] = useState("llama-3.1-8b-instant");

  // Multi-Session Chat History states
  const [sessions, setSessions] = useState(() => {
    const saved = localStorage.getItem("nexus_sessions");
    if (saved) {
      try {
        const parsed = JSON.parse(saved);
        if (Array.isArray(parsed) && parsed.length > 0) return parsed;
      } catch (e) {
        console.error("Failed to parse sessions:", e);
      }
    }
    return [{
      id: "session_default",
      title: "New Session",
      messages: [],
      agentLogs: [],
      currentRoute: ""
    }];
  });

  const [activeSessionId, setActiveSessionId] = useState(() => {
    return localStorage.getItem("nexus_active_session_id") || "session_default";
  });

  // Derive active session states
  const activeSession = sessions.find(s => s.id === activeSessionId) || sessions[0] || {
    id: "session_default",
    title: "New Session",
    messages: [],
    agentLogs: [],
    currentRoute: ""
  };

  const messages = activeSession.messages;
  const agentLogs = activeSession.agentLogs;
  const currentRoute = activeSession.currentRoute;

  // Custom updates that sync with sessions list and localStorage
  const setMessages = (updateFn) => {
    setSessions(prev => {
      const updated = prev.map(s => {
        if (s.id === activeSessionId) {
          const newMsgs = typeof updateFn === 'function' ? updateFn(s.messages) : updateFn;
          return { ...s, messages: newMsgs };
        }
        return s;
      });
      localStorage.setItem("nexus_sessions", JSON.stringify(updated));
      return updated;
    });
  };

  const setAgentLogs = (updateFn) => {
    setSessions(prev => {
      const updated = prev.map(s => {
        if (s.id === activeSessionId) {
          const newLogs = typeof updateFn === 'function' ? updateFn(s.agentLogs) : updateFn;
          return { ...s, agentLogs: newLogs };
        }
        return s;
      });
      localStorage.setItem("nexus_sessions", JSON.stringify(updated));
      return updated;
    });
  };

  const setCurrentRoute = (val) => {
    setSessions(prev => {
      const updated = prev.map(s => {
        if (s.id === activeSessionId) {
          return { ...s, currentRoute: val };
        }
        return s;
      });
      localStorage.setItem("nexus_sessions", JSON.stringify(updated));
      return updated;
    });
  };

  // Multi-Agent states
  const [consoleOpen, setConsoleOpen] = useState(false);
  const [activeAgent, setActiveAgent] = useState(""); // Researcher Agent, Writer Agent
  const [activeThought, setActiveThought] = useState("");
  const [executionPlan, setExecutionPlan] = useState("");

  useEffect(() => {
    localStorage.setItem("nexus_active_session_id", activeSessionId);
  }, [activeSessionId]);

  const ws = useRef(null);
  const chatEndRef = useRef(null);
  const consoleEndRef = useRef(null);

  // Poll server status and fetch documents on load
  useEffect(() => {
    checkServerStatus();
    fetchDocuments();
    connectWebSocket();

    const interval = setInterval(() => {
      checkServerStatus();
      fetchDocuments();
    }, 10000);

    return () => {
      if (ws.current) ws.current.close();
      clearInterval(interval);
    };
  }, []);

  // Scroll to bottom of chat
  useEffect(() => {
    if (chatEndRef.current) {
      chatEndRef.current.scrollIntoView({ behavior: 'smooth' });
    }
  }, [messages, isLoading]);

  // Scroll to bottom of console
  useEffect(() => {
    if (consoleEndRef.current) {
      consoleEndRef.current.scrollIntoView({ behavior: 'smooth' });
    }
  }, [agentLogs, activeThought]);

  const checkServerStatus = async () => {
    try {
      const response = await fetch(`${BACKEND_URL}/api/v1/ingest/documents`);
      if (response.ok) {
        setServerOnline(true);
      } else {
        setServerOnline(false);
      }
    } catch (e) {
      setServerOnline(false);
    }
  };

  const fetchDocuments = async () => {
    try {
      const response = await fetch(`${BACKEND_URL}/api/v1/ingest/documents`);
      if (response.ok) {
        const data = await response.json();
        setDocuments(data.documents || []);
        setTotalChunks(data.total_chunks || 0);
      }
    } catch (e) {
      console.error("Error fetching documents:", e);
    }
  };

  const connectWebSocket = () => {
    setWsStatus("connecting");
    
    // Create new WebSocket client
    const socket = new WebSocket(`${WS_URL}/api/v1/ws/chat`);
    
    socket.onopen = () => {
      setWsStatus("connected");
      console.log("WebSocket connected.");
      checkServerStatus();
      fetchDocuments();
    };

    socket.onclose = () => {
      setWsStatus("disconnected");
      console.log("WebSocket disconnected. Retrying in 5 seconds...");
      setTimeout(connectWebSocket, 5000);
    };

    socket.onerror = (e) => {
      console.error("WebSocket error:", e);
      socket.close();
    };

    socket.onmessage = (event) => {
      const data = JSON.parse(event.data);
      handleWebSocketMessage(data);
    };

    ws.current = socket;
  };

  const handleWebSocketMessage = (data) => {
    const timestamp = new Date().toLocaleTimeString();

    // 1. Handle route verdict
    if (data.step === "route_verdict") {
      setCurrentRoute(data.path);
      setAgentLogs([{
        time: timestamp,
        type: "verdict",
        header: "Query Classified",
        message: `Routed to execution path: ${data.path}`
      }]);
      
      if (data.path === "COMPLEX") {
        setConsoleOpen(true); // Auto-open console for complex queries
      }
    }

    // 2. Handle planning phase
    else if (data.step === "plan_created" || data.step === "plan_error") {
      setExecutionPlan(data.message);
      setAgentLogs(prev => [...prev, {
        time: timestamp,
        type: "plan",
        header: "Supervisor Planning",
        message: data.message
      }]);
    }

    // 3. Handle agent start
    else if (data.step === "agent_start") {
      setActiveAgent(data.agent);
      setActiveThought("");
      setAgentLogs(prev => [...prev, {
        time: timestamp,
        type: "start",
        header: `${data.agent} Activated`,
        message: data.message
      }]);
    }

    // 4. Handle agent thoughts/sub-steps
    else if (data.step === "agent_thought") {
      setActiveThought(data.message);
      setAgentLogs(prev => [...prev, {
        time: timestamp,
        type: "thought",
        header: `${data.agent} Thought`,
        message: data.message
      }]);
    }

    // 5. Handle agent completion
    else if (data.step === "agent_complete") {
      setActiveAgent("");
      setActiveThought("");
      setAgentLogs(prev => [...prev, {
        time: timestamp,
        type: "complete",
        header: `${data.agent} Complete`,
        message: data.message
      }]);
    }

    // 6. Handle plan errors inside coordinator
    else if (data.step === "plan_error") {
      setAgentLogs(prev => [...prev, {
        time: timestamp,
        type: "error",
        header: "Execution Error",
        message: data.message
      }]);
    }

    // 7. Handle final supervisor output
    else if (data.step === "supervisor_complete") {
      setIsLoading(false);
      setActiveAgent("");
      setActiveThought("");
      
      setAgentLogs(prev => [...prev, {
        time: timestamp,
        type: "complete",
        header: "Orchestration Complete",
        message: "Final report synthesized and delivered."
      }]);

      // Add AI response to conversation history
      setMessages(prev => [...prev, {
        sender: "ai",
        text: data.answer,
        cached: data.cached || false,
        latency: data.latency_ms || 0,
        sources: data.source_documents || [],
        logs: data.logs || []
      }]);
    }
  };

  const handleSendQuery = (textToSend = null) => {
    const queryText = textToSend || query;
    if (!queryText.trim()) return;

    if (wsStatus !== "connected") {
      alert("WebSocket is not connected. Re-connecting...");
      connectWebSocket();
      return;
    }

    // Reset interface states for new query
    setIsLoading(true);
    setCurrentRoute("");
    setExecutionPlan("");
    setActiveAgent("");
    setActiveThought("");
    
    // Add user query to conversation history
    setMessages(prev => [...prev, { sender: "user", text: queryText }]);
    
    // Rename session if default title
    if (activeSession.title === "New Session" || activeSession.title === "") {
      setSessions(prev => {
        const updated = prev.map(s => {
          if (s.id === activeSessionId) {
            return { ...s, title: queryText.slice(0, 25) + (queryText.length > 25 ? "..." : "") };
          }
          return s;
        });
        localStorage.setItem("nexus_sessions", JSON.stringify(updated));
        return updated;
      });
    }

    // Clear input
    if (!textToSend) setQuery("");

    // Dispatch query to server
    ws.current.send(JSON.stringify({ query: queryText, model: selectedModel }));
  };

  const handleIngestText = async (e) => {
    e.preventDefault();
    if (!ingestText.trim()) return;

    setIngestLoading(true);
    setIngestSuccess("");

    try {
      const response = await fetch(`${BACKEND_URL}/api/v1/ingest/text`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          text: ingestText,
          source_name: `manual_ingest_${Date.now()}.txt`
        })
      });

      if (response.ok) {
        const data = await response.json();
        setIngestSuccess(`Successfully ingested! Chunks created: ${data.chunks_added}`);
        setIngestText("");
        fetchDocuments();
      } else {
        alert("Failed to ingest text.");
      }
    } catch (err) {
      console.error(err);
      alert("Error connecting to server.");
    } finally {
      setIngestLoading(false);
    }
  };

  const handleIngestDir = async (e) => {
    e.preventDefault();
    if (!ingestDir.trim()) return;

    setIngestLoading(true);
    setIngestSuccess("");

    try {
      const response = await fetch(`${BACKEND_URL}/api/v1/ingest/directory`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ directory_path: ingestDir })
      });

      if (response.ok) {
        const data = await response.json();
        setIngestSuccess(`Successfully scanned directory! Chunks added: ${data.total_chunks_added}`);
        setIngestDir("");
        fetchDocuments();
      } else {
        alert("Failed to ingest directory. Make sure path is valid and within server scope.");
      }
    } catch (err) {
      console.error(err);
      alert("Error connecting to server.");
    } finally {
      setIngestLoading(false);
    }
  };

  const handleNewSession = () => {
    const newSession = {
      id: `session_${Date.now()}`,
      title: "New Session",
      messages: [],
      agentLogs: [],
      currentRoute: ""
    };
    setSessions(prev => {
      const updated = [...prev, newSession];
      localStorage.setItem("nexus_sessions", JSON.stringify(updated));
      return updated;
    });
    setActiveSessionId(newSession.id);
  };

  const handleDeleteSession = (sessionId, e) => {
    e.stopPropagation();
    if (sessions.length === 1) {
      alert("Cannot delete the last session.");
      return;
    }
    const filtered = sessions.filter(s => s.id !== sessionId);
    setSessions(filtered);
    localStorage.setItem("nexus_sessions", JSON.stringify(filtered));
    if (activeSessionId === sessionId) {
      setActiveSessionId(filtered[0].id);
    }
  };

  const handleDeleteDoc = async (sourceName) => {
    if (!window.confirm(`Are you sure you want to delete "${sourceName}" from the database?`)) return;
    try {
      const response = await fetch(`${BACKEND_URL}/api/v1/ingest/document/${encodeURIComponent(sourceName)}`, {
        method: "DELETE"
      });
      if (response.ok) {
        fetchDocuments();
      } else {
        alert("Failed to delete document.");
      }
    } catch (err) {
      console.error(err);
      alert("Error deleting document.");
    }
  };

  const handleDownloadMD = (text, idx) => {
    const blob = new Blob([text], { type: "text/markdown;charset=utf-8;" });
    const url = URL.createObjectURL(blob);
    const link = document.createElement("a");
    link.href = url;
    link.setAttribute("download", `nexus_report_${idx + 1}.md`);
    document.body.appendChild(link);
    link.click();
    document.body.removeChild(link);
  };

  const formatPrintHTML = (text) => {
    let html = text;
    html = html.replace(/^# (.*?)$/gm, '<h1>$1</h1>');
    html = html.replace(/^## (.*?)$/gm, '<h2>$1</h2>');
    html = html.replace(/^### (.*?)$/gm, '<h3>$1</h3>');
    html = html.replace(/\*\*(.*?)\*\*/g, '<strong>$1</strong>');
    html = html.replace(/^- (.*?)$/gm, '<li>$1</li>');
    html = html.split('\n\n').map(p => {
      if (p.startsWith('<h1>') || p.startsWith('<h2>') || p.startsWith('<h3>') || p.startsWith('<li>')) return p;
      return `<p>${p.replace(/\n/g, '<br/>')}</p>`;
    }).join('\n');
    return html;
  };

  const handlePrintPDF = (text) => {
    const printWindow = window.open("", "_blank");
    if (!printWindow) {
      alert("Popup blocked! Please allow popups to print report.");
      return;
    }
    printWindow.document.write(`
      <html>
        <head>
          <title>NexusAI Executive Report</title>
          <style>
            body {
              font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
              padding: 40px;
              color: #333;
              line-height: 1.6;
            }
            h1, h2, h3 { color: #111; margin-top: 20px; }
            pre { background: #f4f4f4; padding: 10px; border-radius: 5px; overflow-x: auto; }
            blockquote { border-left: 4px solid #6366f1; padding-left: 15px; color: #666; margin: 20px 0; font-style: italic; }
            table { border-collapse: collapse; width: 100%; margin: 20px 0; }
            th, td { border: 1px solid #ddd; padding: 8px; text-align: left; }
            th { background-color: #f2f2f2; }
          </style>
        </head>
        <body>
          <div style="max-width: 800px; margin: 0 auto;">
            ${formatPrintHTML(text)}
          </div>
          <script>
            window.onload = function() {
              window.print();
              window.close();
            }
          </script>
        </body>
      </html>
    `);
    printWindow.document.close();
  };

  const handleResetDB = async () => {
    if (!window.confirm("Are you sure you want to delete all documents from the knowledge base? This cannot be undone.")) return;

    try {
      const response = await fetch(`${BACKEND_URL}/api/v1/ingest/reset`, {
        method: "POST"
      });

      if (response.ok) {
        alert("Database reset successfully.");
        fetchDocuments();
      }
    } catch (err) {
      console.error(err);
      alert("Failed to reset database.");
    }
  };

  const prefillQuery = (text) => {
    setQuery(text);
    handleSendQuery(text);
  };

  return (
    <div className="app-container">
      {/* 1. Sidebar Panel */}
      <div className="sidebar">
        <div className="sidebar-header">
          <div className="brand-title">
            <Cpu size={24} />
            <span>NexusAI</span>
          </div>
          <div className="status-badge">
            <span className={`status-dot ${serverOnline ? 'online' : ''}`}></span>
            <span>API {serverOnline ? 'Online' : 'Offline'}</span>
            <span style={{ margin: '0 0.2rem' }}>|</span>
            <span className={`status-dot ${wsStatus === 'connected' ? 'online' : ''}`}></span>
            <span>Sockets {wsStatus === 'connected' ? 'Connected' : 'Connecting'}</span>
          </div>
        </div>

        <div className="sidebar-scrollable">
          {/* Chat History Sessions */}
          <div>
            <div className="section-title" style={{ justifyContent: 'space-between' }}>
              <div style={{ display: 'flex', alignItems: 'center', gap: '0.5rem' }}>
                <Compass size={14} />
                <span>Chat Sessions</span>
              </div>
              <button 
                className="btn" 
                style={{ padding: '0.2rem 0.5rem', fontSize: '0.75rem', borderRadius: '4px' }}
                onClick={handleNewSession}
              >
                + New Chat
              </button>
            </div>
            <div className="sessions-list" style={{ display: 'flex', flexDirection: 'column', gap: '0.3rem', maxHeight: '120px', overflowY: 'auto' }}>
              {sessions.map((s) => (
                <div 
                  className={`session-item ${s.id === activeSessionId ? 'active' : ''}`}
                  key={s.id}
                  onClick={() => setActiveSessionId(s.id)}
                  style={{
                    padding: '0.4rem 0.6rem',
                    borderRadius: '6px',
                    cursor: 'pointer',
                    display: 'flex',
                    justifyContent: 'space-between',
                    alignItems: 'center',
                    fontSize: '0.8rem',
                    transition: 'background 0.2s',
                    background: s.id === activeSessionId ? 'rgba(99, 102, 241, 0.15)' : 'transparent',
                    border: s.id === activeSessionId ? '1px solid rgba(99, 102, 241, 0.3)' : '1px solid transparent'
                  }}
                >
                  <span style={{ 
                    overflow: 'hidden', 
                    textOverflow: 'ellipsis', 
                    whiteSpace: 'nowrap', 
                    maxWidth: '150px',
                    color: s.id === activeSessionId ? 'var(--text-primary)' : 'var(--text-muted)'
                  }}>{s.title}</span>
                  {sessions.length > 1 && (
                    <button 
                      onClick={(e) => handleDeleteSession(s.id, e)}
                      style={{ background: 'none', border: 'none', cursor: 'pointer', padding: 2, display: 'flex', alignItems: 'center' }}
                      title="Delete session"
                    >
                      <Trash2 size={12} style={{ color: 'var(--text-muted)' }} />
                    </button>
                  )}
                </div>
              ))}
            </div>
          </div>

          <div style={{ borderTop: '1px solid var(--border-glass)' }}></div>

          {/* Document Ingestion Forms */}
          <div>
            <div className="section-title">
              <Database size={14} />
              <span>Ingest Knowledge</span>
            </div>
            
            <form onSubmit={handleIngestText} className="ingestion-form">
              <textarea 
                className="input-field"
                placeholder="Paste raw documentation text here..."
                value={ingestText}
                onChange={(e) => setIngestText(e.target.value)}
                disabled={ingestLoading}
              />
              <button className="btn" type="submit" disabled={ingestLoading || !ingestText.trim()}>
                {ingestLoading ? <RefreshCw size={14} className="animate-spin" /> : "Ingest Text"}
              </button>
            </form>

            <div style={{ margin: '1rem 0', borderTop: '1px solid var(--border-glass)' }}></div>

            <form onSubmit={handleIngestDir} className="ingestion-form">
              <input 
                type="text"
                className="input-field"
                placeholder="Absolute directory path..."
                value={ingestDir}
                onChange={(e) => setIngestDir(e.target.value)}
                disabled={ingestLoading}
              />
              <button className="btn btn-secondary" type="submit" disabled={ingestLoading || !ingestDir.trim()}>
                Scan Directory
              </button>
            </form>

            {ingestSuccess && (
              <div style={{ marginTop: '0.75rem', fontSize: '0.75rem', color: 'var(--accent-emerald)', display: 'flex', alignItems: 'center', gap: '0.25rem' }}>
                <CheckCircle size={12} />
                <span>{ingestSuccess}</span>
              </div>
            )}
          </div>

          {/* Active Inventory */}
          <div>
            <div className="section-title" style={{ justifyContent: 'space-between' }}>
              <div style={{ display: 'flex', alignItems: 'center', gap: '0.5rem' }}>
                <BookOpen size={14} />
                <span>Knowledge Base</span>
              </div>
              <span className="route-indicator" style={{ fontSize: '0.65rem' }}>{totalChunks} Chunks</span>
            </div>

            <div className="documents-list">
              {documents.length > 0 ? (
                documents.map((doc, idx) => (
                  <div className="document-item" key={idx}>
                    <div className="document-info">
                      <span className="document-name">{doc.source}</span>
                      <span className="document-chunks">{doc.chunks} chunk(s)</span>
                    </div>
                    <button 
                      className="delete-doc-btn" 
                      onClick={() => handleDeleteDoc(doc.source)}
                      title="Delete document"
                      style={{ background: 'none', border: 'none', cursor: 'pointer', padding: '4px', display: 'flex', alignItems: 'center' }}
                    >
                      <Trash2 size={13} style={{ color: 'var(--text-muted)' }} />
                    </button>
                  </div>
                ))
              ) : (
                <div className="empty-state">No files indexed yet.</div>
              )}
            </div>

            {documents.length > 0 && (
              <button 
                className="btn btn-danger btn-secondary" 
                style={{ marginTop: '1rem', width: '100%', padding: '0.5rem' }}
                onClick={handleResetDB}
              >
                <Trash2 size={12} />
                <span>Reset Database</span>
              </button>
            )}
          </div>
        </div>
      </div>

      {/* 2. Main Workspace (Chat Panel + Dynamic Agent Console) */}
      <div className="workspace">
        <div className="chat-panel">
          <div className="chat-header">
            <div className="chat-title-container" style={{ display: 'flex', alignItems: 'center', gap: '0.75rem' }}>
              <h3>Playground Session</h3>
              <select 
                value={selectedModel}
                onChange={(e) => setSelectedModel(e.target.value)}
                style={{
                  background: 'var(--bg-primary, #0B0F19)',
                  border: '1px solid var(--border-glass, rgba(255,255,255,0.08))',
                  borderRadius: '6px',
                  color: 'var(--text-muted, #94A3B8)',
                  padding: '0.25rem 0.5rem',
                  fontSize: '0.75rem',
                  outline: 'none',
                  cursor: 'pointer'
                }}
              >
                <option value="llama-3.1-8b-instant">Llama 3.1 8B (Instant)</option>
                <option value="llama-3.3-70b-versatile">Llama 3.3 70B (Versatile)</option>
                <option value="mixtral-8x7b-32768">Mixtral 8x7B (Large Context)</option>
              </select>
              {currentRoute && (
                <span className={`route-indicator ${currentRoute.toLowerCase()}`}>
                  {currentRoute} Query
                </span>
              )}
            </div>

            <button 
              className="btn btn-secondary" 
              style={{ padding: '0.4rem 0.8rem', fontSize: '0.8rem' }}
              onClick={() => setConsoleOpen(!consoleOpen)}
            >
              <Terminal size={14} />
              <span>{consoleOpen ? "Hide Console" : "Show Console"}</span>
            </button>
          </div>

          {/* Messages Grid */}
          <div className="chat-messages">
            {messages.length === 0 ? (
              <div style={{ display: 'flex', flexDirection: 'column', alignItems: 'center', justifyContent: 'center', height: '100%', opacity: 0.5, gap: '1rem' }}>
                <Compass size={48} className="text-muted" />
                <p>Welcome to NexusAI. Ask a question to begin.</p>
              </div>
            ) : (
              messages.map((msg, idx) => (
                <div className={`message ${msg.sender === 'user' ? 'user' : 'ai'}`} key={idx}>
                  <div className="avatar">
                    {msg.sender === 'user' ? <User size={16} /> : <Cpu size={16} />}
                  </div>
                  <div className="message-content">
                    <div className="message-text">
                      {msg.sender === 'ai' ? (
                        <div style={{ whiteSpace: 'pre-wrap' }}>{msg.text}</div>
                      ) : (
                        <span>{msg.text}</span>
                      )}
                    </div>

                    {msg.sender === 'ai' && msg.sources && msg.sources.length > 0 && (
                      <div className="sources-container">
                        <div className="sources-title">
                          <BookOpen size={12} />
                          <span>Sources Referenced:</span>
                        </div>
                        <div className="sources-list">
                          {Array.from(new Set(msg.sources.map(s => s.metadata?.source || "Source"))).map((sourceName, sidx) => (
                            <span className="source-tag" key={sidx}>{sourceName}</span>
                          ))}
                        </div>
                      </div>
                    )}

                    {msg.sender === 'ai' && (
                      <div className="message-actions" style={{ display: 'flex', gap: '0.5rem', marginTop: '0.75rem' }}>
                        <button 
                          className="btn btn-secondary" 
                          style={{ padding: '0.2rem 0.5rem', fontSize: '0.7rem' }}
                          onClick={() => handleDownloadMD(msg.text, idx)}
                        >
                          Download Markdown
                        </button>
                        <button 
                          className="btn btn-secondary" 
                          style={{ padding: '0.2rem 0.5rem', fontSize: '0.7rem' }}
                          onClick={() => handlePrintPDF(msg.text)}
                        >
                          Print / Export PDF
                        </button>
                      </div>
                    )}
                  </div>
                </div>
              ))
            )}

            {isLoading && (
              <div className="message ai">
                <div className="avatar">
                  <Cpu size={16} />
                </div>
                <div className="message-content" style={{ padding: '0.75rem 1.25rem' }}>
                  <div className="loading-dots">
                    <span></span>
                    <span></span>
                    <span></span>
                  </div>
                </div>
              </div>
            )}
            <div ref={chatEndRef} />
          </div>

          {/* Inputs Section */}
          <div className="chat-input-area">
            {messages.length === 0 && (
              <div className="suggestions-container">
                <div className="suggestion-chip" onClick={() => prefillQuery("Hi, who are you?")}>
                  "Hi! Who are you?" (SIMPLE)
                </div>
                <div className="suggestion-chip" onClick={() => prefillQuery("What is the default value of semantic cache threshold?")}>
                  "What is the default value of cache threshold?" (KNOWLEDGE)
                </div>
                <div className="suggestion-chip" onClick={() => prefillQuery("Research cache threshold configuration in NexusAI and write a summary report.")}>
                  "Research configurations and write a report." (COMPLEX)
                </div>
              </div>
            )}

            <div className="chat-input-wrapper">
              <textarea 
                className="chat-input"
                placeholder="Ask anything..."
                value={query}
                onChange={(e) => setQuery(e.target.value)}
                onKeyDown={(e) => {
                  if (e.key === 'Enter' && !e.shiftKey) {
                    e.preventDefault();
                    handleSendQuery();
                  }
                }}
                disabled={isLoading}
              />
              <button 
                className="send-btn" 
                onClick={() => handleSendQuery()}
                disabled={isLoading || !query.trim()}
              >
                <Send size={18} />
              </button>
            </div>
          </div>
        </div>

        {/* 3. Multi-Agent Console (Right Sliding Drawer) */}
        <div className={`agent-console ${consoleOpen ? 'open' : ''}`}>
          <div style={{ minWidth: '400px', display: 'flex', flexDirection: 'column', height: '100%', boxSizing: 'border-box' }}>
            <div className="console-header">
              <div className="console-title">
                <Terminal size={14} />
                <span>Agent Activity Monitor</span>
              </div>
              <button className="console-close" onClick={() => setConsoleOpen(false)}>
                <X size={16} />
              </button>
            </div>

            <div className="console-body">
              {/* Active Agent Status Card */}
              {activeAgent ? (
                <div className="agent-card active">
                  <div className="agent-card-header">
                    <div className="agent-avatar">
                      <Cpu size={16} />
                    </div>
                    <div className="agent-info">
                      <span className="agent-name">{activeAgent}</span>
                      <span className="agent-role">Processing Work...</span>
                    </div>
                  </div>
                  <div className="agent-pulse-indicator">
                    <span className="agent-pulse-dot"></span>
                    <span>Active</span>
                  </div>
                  {activeThought && (
                    <div className="agent-thought-bubble">
                      {activeThought}
                    </div>
                  )}
                </div>
              ) : (
                <div className="agent-card" style={{ opacity: 0.6, borderStyle: 'dashed' }}>
                  <div className="agent-card-header">
                    <div className="agent-avatar" style={{ background: 'transparent' }}>
                      <Shield size={16} />
                    </div>
                    <div className="agent-info">
                      <span className="agent-name">Supervisor Agent</span>
                      <span className="agent-role">Standby Mode</span>
                    </div>
                  </div>
                </div>
              )}

              {/* Execution Plan View */}
              {executionPlan && (
                <div style={{ background: 'rgba(255, 255, 255, 0.02)', padding: '1rem', borderRadius: '8px', border: '1px solid var(--border-glass)' }}>
                  <div style={{ fontSize: '0.7rem', color: 'var(--text-muted)', textTransform: 'uppercase', marginBottom: '0.25rem', fontFamily: 'var(--font-mono)' }}>Active Directives</div>
                  <div style={{ fontSize: '0.8rem', display: 'flex', alignItems: 'center', gap: '0.5rem' }}>
                    <ArrowRight size={14} style={{ color: 'var(--accent-indigo)' }} />
                    <span>{executionPlan}</span>
                  </div>
                </div>
              )}

              {/* Real-time Logger Terminal */}
              <div className="logs-container">
                <span className="logs-title">System Log Stream</span>
                <div className="logs-feed">
                  {agentLogs.length === 0 ? (
                    <div style={{ color: 'var(--text-dark)', fontStyle: 'italic', padding: '1rem 0' }}>Logs terminal waiting for execution triggers...</div>
                  ) : (
                    agentLogs.map((log, lidx) => (
                      <div className="log-entry" key={lidx}>
                        <span className="log-time">[{log.time}]</span>
                        <span className={`log-header ${log.type}`}>
                          {log.type === 'verdict' && "⚡"}
                          {log.type === 'plan' && "⚙️"}
                          {log.type === 'start' && "▶️"}
                          {log.type === 'thought' && "💭"}
                          {log.type === 'complete' && "✅"}
                          {log.type === 'error' && "❌"}
                          {log.header}
                        </span>
                        <span className="log-message">{log.message}</span>
                      </div>
                    ))
                  )}
                  <div ref={consoleEndRef} />
                </div>
              </div>
            </div>
          </div>
        </div>
      </div>
    </div>
  );
}

export default App;
