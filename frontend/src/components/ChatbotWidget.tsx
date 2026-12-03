import React, { useEffect, useRef, useState } from 'react';
import { Bot, Mic, Send, Square, Volume2, VolumeX, X } from 'lucide-react';
import { API_BASE, apiFetch, apiJson } from '../api';
import { Lang, TRANSLATIONS, Theme } from '../i18n';

interface ChatAction {
  type: 'set_theme' | 'set_language' | 'navigate' | 'start_training';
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
  onStartTraining: (model: string) => Promise<void>;
}

export const ChatbotWidget: React.FC<Props> = ({
  lang,
  theme,
  currentRoute,
  onSetTheme,
  onSetLang,
  onNavigate,
  onStartTraining,
}) => {
  const t = TRANSLATIONS[lang].chat;
  const [open, setOpen] = useState(false);
  const [input, setInput] = useState('');
  const [busy, setBusy] = useState(false);
  const [recordingAudio, setRecordingAudio] = useState(false);
  const [ttsEnabled, setTtsEnabled] = useState(true);
  const [openaiStatus, setOpenaiStatus] = useState<{
    openai_configured: boolean;
    model: string;
    transcription_model?: string;
    speech_model?: string;
    voice_transcription_ready?: boolean;
    voice_speech_ready?: boolean;
  } | null>(null);
  const [messages, setMessages] = useState<Message[]>([{ role: 'assistant', content: t.welcome }]);

  const mediaRecRef = useRef<MediaRecorder | null>(null);
  const chunksRef = useRef<Blob[]>([]);
  const listRef = useRef<HTMLDivElement | null>(null);
  const speechRef = useRef<HTMLAudioElement | null>(null);
  const speechUrlRef = useRef<string | null>(null);

  useEffect(() => {
    if (open && !openaiStatus) {
      apiFetch('/api/chat/status')
        .then(setOpenaiStatus)
        .catch(() => setMessages((prev) => [...prev, { role: 'assistant', content: t.openaiUnavailable }]));
    }
  }, [open, openaiStatus, t.openaiUnavailable]);

  useEffect(() => {
    listRef.current?.scrollTo({ top: listRef.current.scrollHeight, behavior: 'smooth' });
  }, [messages, open]);

  const stopSpeech = () => {
    speechRef.current?.pause();
    speechRef.current = null;
    if (speechUrlRef.current) URL.revokeObjectURL(speechUrlRef.current);
    speechUrlRef.current = null;
  };

  useEffect(() => () => stopSpeech(), []);

  const speak = async (text: string, targetLang: Lang) => {
    if (!ttsEnabled || !openaiStatus?.voice_speech_ready) return;
    try {
      const response = await fetch(`${API_BASE}/api/chat/speech`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ text, language: targetLang }),
      });
      if (!response.ok) {
        const detail = await response.json().catch(() => null);
        throw new Error(detail?.detail || `HTTP ${response.status}`);
      }
      stopSpeech();
      const url = URL.createObjectURL(await response.blob());
      speechUrlRef.current = url;
      const audio = new Audio(url);
      speechRef.current = audio;
      audio.onended = stopSpeech;
      await audio.play();
    } catch (error: any) {
      setMessages((prev) => [...prev, {
        role: 'assistant',
        content: t.ttsError.replace('{error}', error.message || 'error'),
      }]);
    }
  };

  const applyActions = async (actions: ChatAction[]) => {
    let nextLang = lang;
    for (const act of actions) {
      if (act.type === 'set_theme' && (act.value === 'dark' || act.value === 'light')) {
        onSetTheme(act.value, 'chatbot');
      } else if (act.type === 'set_language' && (act.value === 'es' || act.value === 'en')) {
        nextLang = act.value;
        onSetLang(act.value, 'chatbot');
      } else if (act.type === 'navigate') {
        onNavigate(act.value);
      } else if (act.type === 'start_training') {
        await onStartTraining(act.value);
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
      const newLang = await applyActions(res.actions || []);
      setMessages((prev) => [...prev, { role: 'assistant', content: res.reply, actions: res.actions }]);
      await speak(res.reply, newLang);
    } catch (e: any) {
      setMessages((prev) => [...prev, { role: 'assistant', content: `Error: ${e.message}` }]);
    } finally {
      setBusy(false);
    }
  };

  const toggleAudioRecording = async () => {
    if (recordingAudio && mediaRecRef.current) {
      mediaRecRef.current.stop();
      setRecordingAudio(false);
      return;
    }
    if (!openaiStatus?.voice_transcription_ready) {
      setMessages((prev) => [...prev, { role: 'assistant', content: t.voiceUnavailable }]);
      return;
    }
    if (!navigator.mediaDevices?.getUserMedia || typeof MediaRecorder === 'undefined') {
      setMessages((prev) => [...prev, { role: 'assistant', content: t.voiceMicUnavailable }]);
      return;
    }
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
        if (!blob.size) {
          setMessages((prev) => [...prev, { role: 'assistant', content: t.voiceNoSpeech }]);
          return;
        }
        setBusy(true);
        try {
          const res = await fetch(`${API_BASE}/api/chat/transcribe?language=${lang}&filename=voice.webm`, {
            method: 'POST',
            headers: { 'Content-Type': blob.type || 'audio/webm' },
            body: blob,
          });
          const j = await res.json();
          if (!res.ok) throw new Error(j.detail || `HTTP ${res.status}`);
          if (!j.text?.trim()) throw new Error(t.voiceNoSpeech);
          setBusy(false);
          await sendMessage(j.text.trim());
        } catch (err: any) {
          setMessages((prev) => [...prev, {
            role: 'assistant',
            content: t.voiceError.replace('{error}', err.message),
          }]);
        } finally {
          setBusy(false);
        }
      };
      mediaRecRef.current = mr;
      mr.start();
      setRecordingAudio(true);
    } catch (err: any) {
      setMessages((prev) => [...prev, {
        role: 'assistant',
        content: t.voiceError.replace('{error}', err.message),
      }]);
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
                {openaiStatus?.openai_configured
                  ? `${t.openaiReady} (${openaiStatus.model}; ${openaiStatus.transcription_model}; ${openaiStatus.speech_model})`
                  : t.openaiFallback}
              </div>
              {openaiStatus && !openaiStatus.voice_transcription_ready && (
                <div style={{ fontSize: '0.72rem', color: 'var(--text-muted)' }}>{t.voiceUnavailable}</div>
              )}
            </div>
            <div className="row" style={{ gap: '0.35rem' }}>
              <button
                type="button"
                className="btn"
                style={{ padding: '0.3rem 0.45rem' }}
                title={ttsEnabled ? t.ttsOn : t.ttsOff}
                onClick={() => {
                  if (ttsEnabled) stopSpeech();
                  setTtsEnabled((v) => !v);
                }}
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
            {recordingAudio && (
              <div className="chat-bubble assistant chat-recording" role="status" aria-live="polite">
                <span className="chat-recording-indicator" aria-hidden="true" />
                <span>{t.recording}</span>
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
              className={`btn ${recordingAudio ? 'btn-primary' : ''}`}
              title={recordingAudio ? t.micStop : openaiStatus?.voice_transcription_ready ? t.micStart : t.voiceUnavailable}
              aria-label={recordingAudio ? t.micStop : t.micStart}
              onClick={toggleAudioRecording}
              disabled={!openaiStatus?.voice_transcription_ready || busy}
              style={{ padding: '0.45rem' }}
            >
              {recordingAudio ? <Square size={16} fill="currentColor" /> : <Mic size={16} />}
            </button>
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
