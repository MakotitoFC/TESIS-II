import React, { useEffect, useRef, useState } from 'react';
import { Bot, Mic, MicOff, Send, Volume2, VolumeX, X } from 'lucide-react';
import { API_BASE, apiFetch, apiJson } from '../api';
import { Lang, TRANSLATIONS, Theme } from '../i18n';

interface ChatAction {
  type: 'set_theme' | 'set_language' | 'navigate';
  value: string;
}

interface Message {
  role: 'user' | 'assistant';
  content: string;
  actions?: ChatAction[];
}

interface Props {
  lang: Lang;
  theme: Theme;
  currentRoute: string;
  onSetTheme: (t: Theme, actor?: string) => void;
  onSetLang: (l: Lang, actor?: string) => void;
  onNavigate: (route: string) => void;
}

export const ChatbotWidget: React.FC<Props> = ({
  lang,
  theme,
  currentRoute,
  onSetTheme,
  onSetLang,
  onNavigate,
}) => {
  const t = TRANSLATIONS[lang].chat;
  const [open, setOpen] = useState(false);
  const [input, setInput] = useState('');
  const [busy, setBusy] = useState(false);
  const [listening, setListening] = useState(false);
  const [recordingWhisper, setRecordingWhisper] = useState(false);
  const [ttsEnabled, setTtsEnabled] = useState(true);
  const [openaiStatus, setOpenaiStatus] = useState<{ openai_configured: boolean; model: string; voice_whisper_ready?: boolean } | null>(null);
  const [messages, setMessages] = useState<Message[]>([{ role: 'assistant', content: t.welcome }]);

  const recognitionRef = useRef<any>(null);
  const mediaRecRef = useRef<MediaRecorder | null>(null);
  const chunksRef = useRef<Blob[]>([]);
  const listRef = useRef<HTMLDivElement | null>(null);

  useEffect(() => {
    if (open && !openaiStatus) {
      apiFetch('/api/chat/status').then(setOpenaiStatus).catch(() => {});
    }
  }, [open, openaiStatus]);

  useEffect(() => {
    listRef.current?.scrollTo({ top: listRef.current.scrollHeight, behavior: 'smooth' });
  }, [messages, open]);

  const speak = (text: string, targetLang: Lang) => {
    if (!ttsEnabled || typeof window === 'undefined' || !('speechSynthesis' in window)) return;
    try {
      window.speechSynthesis.cancel();
      const u = new SpeechSynthesisUtterance(text);
      u.lang = targetLang === 'es' ? 'es-ES' : 'en-US';
      window.speechSynthesis.speak(u);
    } catch {
      // ignore TTS errors
    }
  };

  const applyActions = (actions: ChatAction[]) => {
    let nextLang = lang;
    for (const act of actions) {
      if (act.type === 'set_theme' && (act.value === 'dark' || act.value === 'light')) {
        onSetTheme(act.value, 'chatbot');
      } else if (act.type === 'set_language' && (act.value === 'es' || act.value === 'en')) {
        nextLang = act.value;
        onSetLang(act.value, 'chatbot');
      } else if (act.type === 'navigate') {
        onNavigate(act.value);
      }
    }
    return nextLang;
  };

  const sendMessage = async (textOverride?: string) => {
    const msg = (textOverride ?? input).trim();
    if (!msg || busy) return;
    if (!textOverride) setInput('');
    const nextHistory = [...messages, { role: 'user' as const, content: msg }];
    setMessages(nextHistory);
    setBusy(true);
    try {
      const res = await apiJson<{ reply: string; actions: ChatAction[]; used_openai: boolean }>('/api/chat', 'POST', {
        message: msg,
        language: lang,
        theme,
        current_route: currentRoute,
        history: nextHistory.slice(-8).map((m) => ({ role: m.role, content: m.content })),
      });
      const newLang = applyActions(res.actions || []);
      setMessages((prev) => [...prev, { role: 'assistant', content: res.reply, actions: res.actions }]);
      speak(res.reply, newLang);
    } catch (e: any) {
      setMessages((prev) => [...prev, { role: 'assistant', content: `Error: ${e.message}` }]);
    } finally {
      setBusy(false);
    }
  };

  const toggleWebSpeech = () => {
    const SpeechRec = (window as any).SpeechRecognition || (window as any).webkitSpeechRecognition;
    if (!SpeechRec) {
      toggleWhisperRecording();
      return;
    }
    if (listening && recognitionRef.current) {
      recognitionRef.current.stop();
      setListening(false);
      return;
    }
    const rec = new SpeechRec();
    rec.lang = lang === 'es' ? 'es-ES' : 'en-US';
    rec.interimResults = false;
    rec.maxAlternatives = 1;
    rec.onresult = (ev: any) => {
      const transcript = ev.results?.[0]?.[0]?.transcript || '';
      setListening(false);
      if (transcript.trim()) sendMessage(transcript.trim());
    };
    rec.onerror = () => setListening(false);
    rec.onend = () => setListening(false);
    recognitionRef.current = rec;
    setListening(true);
    rec.start();
  };

  const toggleWhisperRecording = async () => {
    if (recordingWhisper && mediaRecRef.current) {
      mediaRecRef.current.stop();
      setRecordingWhisper(false);
      return;
    }
    if (!navigator.mediaDevices?.getUserMedia) return;
    try {
      const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
      const mr = new MediaRecorder(stream);
      chunksRef.current = [];
      mr.ondataavailable = (e) => {
        if (e.data.size > 0) chunksRef.current.push(e.data);
      };
      mr.onstop = async () => {
        stream.getTracks().forEach((tr) => tr.stop());
        const blob = new Blob(chunksRef.current, { type: mr.mimeType || 'audio/webm' });
        setBusy(true);
        try {
          const buf = await blob.arrayBuffer();
          const bytes = new Uint8Array(buf);
          let bin = '';
          bytes.forEach((b) => { bin += String.fromCharCode(b); });
          const res = await fetch(`${API_BASE}/api/chat/transcribe`, {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({
              audio_base64: btoa(bin),
              filename: 'voice.webm',
              mime_type: blob.type || 'audio/webm',
              language: lang,
            }),
          });
          const j = await res.json();
          if (res.ok && j.text) {
            setBusy(false);
            await sendMessage(j.text);
          } else {
            setMessages((p) => [...p, { role: 'assistant', content: j.detail || 'Whisper error' }]);
          }
        } catch (err: any) {
          setMessages((p) => [...p, { role: 'assistant', content: `Whisper error: ${err.message}` }]);
        } finally {
          setBusy(false);
        }
      };
      mediaRecRef.current = mr;
      mr.start();
      setRecordingWhisper(true);
    } catch (err: any) {
      setMessages((p) => [...p, { role: 'assistant', content: `Mic error: ${err.message}` }]);
    }
  };

  return (
    <>
      <button
        type="button"
        className="btn btn-primary chat-fab"
        onClick={() => setOpen((o) => !o)}
        aria-label={t.title}
      >
        <Bot size={18} />
        <span>{t.title}</span>
      </button>

      {open && (
        <div className="chat-panel" role="dialog" aria-label={t.title}>
          <div className="chat-head">
            <div>
              <div style={{ fontWeight: 700, fontSize: '0.92rem' }}>{t.title}</div>
              <div style={{ fontSize: '0.73rem', color: 'var(--text-muted)' }}>
                {openaiStatus?.openai_configured ? `${t.openaiReady} (${openaiStatus.model})` : t.openaiFallback}
              </div>
            </div>
            <div className="row" style={{ gap: '0.35rem' }}>
              <button
                type="button"
                className="btn"
                style={{ padding: '0.3rem 0.45rem' }}
                title={ttsEnabled ? t.ttsOn : t.ttsOff}
                onClick={() => setTtsEnabled((v) => !v)}
              >
                {ttsEnabled ? <Volume2 size={15} /> : <VolumeX size={15} />}
              </button>
              <button
                type="button"
                className="btn"
                style={{ padding: '0.3rem 0.45rem' }}
                onClick={() => setOpen(false)}
              >
                <X size={15} />
              </button>
            </div>
          </div>

          <div className="chat-messages" ref={listRef}>
            {messages.map((m, i) => (
              <div key={i} className={`chat-bubble ${m.role}`}>
                <div>{m.content}</div>
                {m.actions && m.actions.length > 0 && (
                  <div style={{ marginTop: '0.3rem', display: 'flex', gap: '0.25rem', flexWrap: 'wrap' }}>
                    {m.actions.map((a, idx) => (
                      <span key={idx} className="badge">{`${a.type}: ${a.value}`}</span>
                    ))}
                  </div>
                )}
              </div>
            ))}
            {(listening || recordingWhisper) && (
              <div className="chat-bubble assistant">
                {recordingWhisper ? t.recording : t.listening}
              </div>
            )}
          </div>

          <div className="chat-chips">
            {t.chips.map((c) => (
              <button key={c} type="button" className="chip-btn" onClick={() => sendMessage(c)}>
                {c}
              </button>
            ))}
          </div>

          <form
            className="chat-input-row"
            onSubmit={(e) => {
              e.preventDefault();
              sendMessage();
            }}
          >
            <button
              type="button"
              className={`btn ${listening ? 'btn-primary' : ''}`}
              title={listening ? t.micStop : t.micStart}
              onClick={toggleWebSpeech}
              style={{ padding: '0.45rem' }}
            >
              {listening ? <MicOff size={16} /> : <Mic size={16} />}
            </button>
            {openaiStatus?.voice_whisper_ready && (
              <button
                type="button"
                className={`btn ${recordingWhisper ? 'btn-primary' : ''}`}
                title={recordingWhisper ? t.whisperStop : t.whisperStart}
                onClick={toggleWhisperRecording}
                style={{ padding: '0.42rem 0.55rem', fontSize: '0.72rem' }}
              >
                {recordingWhisper ? '■' : 'W'}
              </button>
            )}
            <input
              style={{ flex: 1, minWidth: 0 }}
              value={input}
              onChange={(e) => setInput(e.target.value)}
              placeholder={t.placeholder}
              disabled={busy}
            />
            <button type="submit" className="btn btn-primary" disabled={busy} style={{ padding: '0.45rem 0.65rem' }}>
              <Send size={15} />
            </button>
          </form>
        </div>
      )}
    </>
  );
};
