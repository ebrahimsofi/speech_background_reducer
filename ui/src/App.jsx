import { useState, useRef } from 'react'
import axios from 'axios'
import { motion, AnimatePresence } from 'framer-motion'
import { Upload, FileAudio, FileVideo, Zap, Activity, Cpu, Download, Play, Pause, Loader2, Music } from 'lucide-react'
import './index.css'

function App() {
  const [file, setFile] = useState(null)
  const [mode, setMode] = useState('fast')
  const [processing, setProcessing] = useState(false)
  const [resultUrl, setResultUrl] = useState(null)
  const [resultType, setResultType] = useState('audio/wav')
  const fileInputRef = useRef(null)

  const handleDrop = (e) => {
    e.preventDefault()
    if (e.dataTransfer.files && e.dataTransfer.files[0]) {
      setFile(e.dataTransfer.files[0])
      setResultUrl(null)
    }
  }

  const handleUploadClick = () => {
    fileInputRef.current?.click()
  }

  const handleFileChange = (e) => {
    if (e.target.files && e.target.files[0]) {
      setFile(e.target.files[0])
      setResultUrl(null)
    }
  }

  const loadDemoFile = async () => {
    try {
      setProcessing(true)
      const response = await axios.get('http://127.0.0.1:8000/demo_sample', { responseType: 'blob' })
      const demoFile = new File([response.data], "demo_sample.wav", { type: "audio/wav" })
      setFile(demoFile)
      setResultUrl(null)
    } catch (error) {
      console.error("Failed to load demo:", error)
      alert("Could not load demo file.")
    } finally {
      setProcessing(false)
    }
  }

  const processFile = async () => {
    if (!file) return

    setProcessing(true)
    setResultUrl(null)

    const formData = new FormData()
    formData.append('file', file)
    formData.append('mode', mode)

    try {
      const response = await axios.post('http://127.0.0.1:8000/process', formData, {
        responseType: 'blob',
      })

      const url = window.URL.createObjectURL(new Blob([response.data]))
      setResultUrl(url)

      if (file.type.startsWith("video")) {
        setResultType(file.type)
      } else {
        setResultType("audio/wav")
      }

    } catch (error) {
      console.error("Error processing file:", error)
      alert("Failed to process file.")
    } finally {
      setProcessing(false)
    }
  }

  return (
    <div className="min-h-screen flex flex-col items-center justify-center p-4">
      <motion.div
        initial={{ opacity: 0, y: 20 }}
        animate={{ opacity: 1, y: 0 }}
        className="glass-card w-full max-w-2xl"
      >
        <header className="mb-8 text-left flex justify-between items-end">
          <div>
            <h1 className="text-4xl font-bold bg-clip-text text-transparent bg-gradient-to-r from-blue-400 to-purple-600">
              Noise Reducer
            </h1>
            <p className="text-gray-400 mt-2">
              Professional speech enhancement using Hybrid DSP + Deep Learning.
            </p>
          </div>
          <button
            onClick={loadDemoFile}
            className="text-xs text-blue-400 hover:text-blue-300 flex items-center gap-1 border border-blue-500/30 px-3 py-1 rounded-full hover:bg-blue-500/10 transition-colors"
          >
            <Music size={12} /> Try Demo File
          </button>
        </header>

        <main className="space-y-6">
          {/* Upload Area */}
          <div
            className={`dropzone text-center ${file ? 'border-green-500/50 bg-green-500/5' : ''}`}
            onDragOver={(e) => e.preventDefault()}
            onDrop={handleDrop}
            onClick={handleUploadClick}
          >
            <input
              type="file"
              ref={fileInputRef}
              className="hidden"
              onChange={handleFileChange}
              accept="audio/*,video/*"
            />

            <AnimatePresence mode="wait">
              {file ? (
                <motion.div
                  key="file"
                  initial={{ scale: 0.8, opacity: 0 }}
                  animate={{ scale: 1, opacity: 1 }}
                  exit={{ scale: 0.8, opacity: 0 }}
                  className="flex flex-col items-center gap-2"
                >
                  {file.type.startsWith('video') ? <FileVideo size={48} className="text-blue-400" /> : <FileAudio size={48} className="text-purple-400" />}
                  <span className="text-lg font-medium">{file.name}</span>
                  <span className="text-sm text-gray-500">{(file.size / 1024 / 1024).toFixed(2)} MB</span>
                </motion.div>
              ) : (
                <motion.div
                  key="empty"
                  initial={{ scale: 0.8, opacity: 0 }}
                  animate={{ scale: 1, opacity: 1 }}
                  exit={{ scale: 0.8, opacity: 0 }}
                  className="flex flex-col items-center gap-2 text-gray-400"
                >
                  <Upload size={48} />
                  <span className="text-lg">Drag & Drop or Click to Upload</span>
                  <span className="text-xs">Supports WAV, MP3, MP4, MKV...</span>
                </motion.div>
              )}
            </AnimatePresence>
          </div>

          {/* Controls */}
          {file && (
            <motion.div
              initial={{ opacity: 0, height: 0 }}
              animate={{ opacity: 1, height: 'auto' }}
              className="flex flex-col sm:flex-row gap-4 justify-between items-center bg-black/20 p-4 rounded-xl"
            >
              <div className="flex items-center gap-4 w-full sm:w-auto">
                <label className="text-sm text-gray-400">Mode:</label>
                <div className="flex bg-black/40 rounded-lg p-1">
                  {['fast', 'strong', 'hybrid'].map((m) => (
                    <button
                      key={m}
                      onClick={() => setMode(m)}
                      className={`px-4 py-1.5 rounded-md text-sm capitalize transition-all ${mode === m ? 'bg-gray-700 text-white shadow-md' : 'text-gray-400 hover:text-white'
                        }`}
                    >
                      {m}
                    </button>
                  ))}
                </div>
              </div>

              <div className="flex items-center gap-2 text-xs text-gray-500">
                {mode === 'fast' && <><Zap size={14} className="text-yellow-500" /> DSP Only</>}
                {mode === 'strong' && <><Cpu size={14} className="text-red-500" /> Deep Learning</>}
                {mode === 'hybrid' && <><Activity size={14} className="text-green-500" /> VAD + Hybrid</>}
              </div>

              <button
                onClick={processFile}
                disabled={processing}
                className="btn-primary flex items-center gap-2 w-full sm:w-auto justify-center"
              >
                {processing ? <Loader2 className="animate-spin" size={20} /> : <Zap size={20} />}
                {processing ? 'Processing...' : 'Denoise'}
              </button>
            </motion.div>
          )}

          {/* Result */}
          {resultUrl && (
            <motion.div
              initial={{ opacity: 0, y: 10 }}
              animate={{ opacity: 1, y: 0 }}
              className="glass-card border-green-500/20 bg-green-500/5 mt-6"
            >
              <h3 className="text-lg font-semibold mb-4 text-green-400 flex items-center gap-2">
                <Download size={20} /> Success!
              </h3>

              <div className="w-full bg-black/40 rounded-lg p-4 mb-4">
                {resultType.startsWith("video") ? (
                  <video src={resultUrl} controls className="w-full rounded-lg max-h-64" />
                ) : (
                  <audio src={resultUrl} controls className="w-full" />
                )}
              </div>

              <div className="flex justify-end">
                <a
                  href={resultUrl}
                  download={`cleaned_${file.name}`}
                  className="btn-primary flex items-center gap-2 bg-gradient-to-r from-green-500 to-emerald-600"
                >
                  <Download size={18} /> Download
                </a>
              </div>
            </motion.div>
          )}
        </main>
      </motion.div>
    </div>
  )
}

export default App
