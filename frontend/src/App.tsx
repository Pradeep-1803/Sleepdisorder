import { useState } from 'react'
import { Moon, Brain, Activity, Heart, AlertCircle, CheckCircle } from 'lucide-react'
import SleepAssessmentForm from './components/SleepAssessmentForm.tsx'
import PredictionResults from './components/PredictionResults.tsx'
import { PredictionRequest, PredictionResponse } from './types/api.ts'
import { predictSleepDisorder } from './services/api.ts'

function App() {
  const [isLoading, setIsLoading] = useState(false)
  const [prediction, setPrediction] = useState<PredictionResponse | null>(null)
  const [error, setError] = useState<string | null>(null)

  const handleSubmit = async (data: PredictionRequest) => {
    setIsLoading(true)
    setError(null)
    setPrediction(null)

    try {
      const result = await predictSleepDisorder(data)
      setPrediction(result)
    } catch (err) {
      // Extract detailed error message from API response
      if (err && typeof err === 'object' && 'response' in err) {
        const axiosError = err as { response?: { data?: { detail?: string } } }
        const detail = axiosError.response?.data?.detail
        if (detail) {
          // Handle array of validation errors
          if (Array.isArray(detail)) {
            const errorMessages = detail.map((d: { msg?: string; input?: string }) => d.msg || JSON.stringify(d))
            setError(errorMessages.join('; '))
          } else {
            setError(detail)
          }
        } else {
          setError('An error occurred during prediction')
        }
      } else {
        setError(err instanceof Error ? err.message : 'An error occurred during prediction')
      }
    } finally {
      setIsLoading(false)
    }
  }

  const handleReset = () => {
    setPrediction(null)
    setError(null)
  }

  return (
    <div className="min-h-screen relative">
      <div className="app-background" />
      {/* Header */}
      <header className="glass-card rounded-none border-x-0 border-t-0 px-6 py-4">
        <div className="max-w-6xl mx-auto flex items-center justify-between">
          <div className="flex items-center gap-3">
            <div className="relative">
              <Moon className="w-10 h-10 text-[#00f5ff]" />
              <div className="absolute -inset-1 bg-[#00f5ff]/20 rounded-full blur-xl animate-pulse-glow" />
            </div>
            <div>
              <h1 className="text-2xl font-bold gradient-text">SleepWell AI</h1>
              <p className="text-sm text-white/60">Intelligent Sleep Disorder Prediction</p>
            </div>
          </div>
          
          <div className="flex items-center gap-2 px-4 py-2 glass-card rounded-full">
            <Brain className="w-5 h-5 text-[#bf00ff]" />
            <span className="text-sm font-medium">DSERN v2</span>
            <span className="text-white/40">|</span>
            <span className="text-sm text-[#00f5ff]">93.81% Accuracy</span>
          </div>
        </div>
      </header>

      {/* Main Content */}
      <main className="max-w-6xl mx-auto px-6 py-8">
        {!prediction ? (
          <div className="grid lg:grid-cols-2 gap-8">
            {/* Form Section */}
            <div className="animate-slide-up">
              <SleepAssessmentForm 
                onSubmit={handleSubmit} 
                isLoading={isLoading}
              />
              
              {error && (
                <div className="mt-4 glass-card border-red-500/50 p-4 flex items-center gap-3">
                  <AlertCircle className="w-5 h-5 text-red-400 flex-shrink-0" />
                  <p className="text-red-300">{error}</p>
                </div>
              )}
            </div>

            {/* Info Section */}
            <div className="space-y-6">
              <div className="glass-card p-6">
                <h2 className="text-xl font-semibold mb-4 flex items-center gap-2">
                  <Activity className="w-5 h-5 text-[#00f5ff]" />
                  How It Works
                </h2>
                <div className="space-y-4">
                  <div className="flex items-start gap-4">
                    <div className="w-8 h-8 rounded-full bg-[#00f5ff]/20 flex items-center justify-center text-[#00f5ff] font-bold flex-shrink-0">
                      1
                    </div>
                    <div>
                      <h3 className="font-medium">Enter Your Data</h3>
                      <p className="text-sm text-white/60">Provide your sleep and health information</p>
                    </div>
                  </div>
                  <div className="flex items-start gap-4">
                    <div className="w-8 h-8 rounded-full bg-[#bf00ff]/20 flex items-center justify-center text-[#bf00ff] font-bold flex-shrink-0">
                      2
                    </div>
                    <div>
                      <h3 className="font-medium">AI Analysis</h3>
                      <p className="text-sm text-white/60">Our DSERN v2 model analyzes 16 key features</p>
                    </div>
                  </div>
                  <div className="flex items-start gap-4">
                    <div className="w-8 h-8 rounded-full bg-[#ff00aa]/20 flex items-center justify-center text-[#ff00aa] font-bold flex-shrink-0">
                      3
                    </div>
                    <div>
                      <h3 className="font-medium">Get Results</h3>
                      <p className="text-sm text-white/60">Receive predictions with personalized recommendations</p>
                    </div>
                  </div>
                </div>
              </div>

              <div className="glass-card p-6">
                <h2 className="text-xl font-semibold mb-4 flex items-center gap-2">
                  <Heart className="w-5 h-5 text-[#ff00aa]" />
                  Predicted Conditions
                </h2>
                <div className="space-y-3">
                  <div className="flex items-center justify-between p-3 rounded-lg bg-white/5">
                    <span className="text-yellow-400 font-medium">Insomnia</span>
                    <span className="text-sm text-white/60">Difficulty sleeping</span>
                  </div>
                  <div className="flex items-center justify-between p-3 rounded-lg bg-white/5">
                    <span className="text-green-400 font-medium">None</span>
                    <span className="text-sm text-white/60">Healthy sleep</span>
                  </div>
                  <div className="flex items-center justify-between p-3 rounded-lg bg-white/5">
                    <span className="text-red-400 font-medium">Sleep Apnea</span>
                    <span className="text-sm text-white/60">Breathing interruptions</span>
                  </div>
                </div>
              </div>

              <div className="glass-card p-6 border-[#00f5ff]/30">
                <div className="flex items-center gap-2 mb-2">
                  <CheckCircle className="w-5 h-5 text-[#00f5ff]" />
                  <span className="font-semibold">Validated Model</span>
                </div>
                <p className="text-sm text-white/70">
                  Trained on Sleep Health & Lifestyle Dataset with 93.81% accuracy. 
                  Uses 7-model ensemble for robust predictions.
                </p>
              </div>
            </div>
          </div>
        ) : (
          <PredictionResults 
            prediction={prediction} 
            onNewPrediction={handleReset}
          />
        )}
      </main>

      {/* Footer */}
      <footer className="glass-card rounded-none border-x-0 border-b-0 px-6 py-4 mt-auto">
        <div className="max-w-6xl mx-auto text-center text-sm text-white/40">
          <p>SleepWell AI Buddy &copy; 2026 | Powered by DSERN v2 Neural Network</p>
          <p className="mt-1">For educational purposes only. Consult healthcare professionals for medical advice.</p>
        </div>
      </footer>
    </div>
  )
}

export default App
