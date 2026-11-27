import { PieChart, Pie, Cell, ResponsiveContainer, BarChart, Bar, XAxis, YAxis, Tooltip } from 'recharts';
import { Brain, ArrowLeft, AlertTriangle, CheckCircle, Info, Activity, Target, MessageSquare } from 'lucide-react';
import { PredictionResponse } from '../types/api';

interface Props {
  prediction: PredictionResponse;
  onNewPrediction: () => void;
}

const PREDICTION_COLORS: Record<string, string> = {
  'Insomnia': '#fbbf24',
  'None': '#4ade80',
  'Sleep Apnea': '#f87171'
};

export default function PredictionResults({ prediction, onNewPrediction }: Props) {
  const pieData = [
    { name: 'Insomnia', value: prediction.probabilities['Insomnia'] * 100 },
    { name: 'None', value: prediction.probabilities['None'] * 100 },
    { name: 'Sleep Apnea', value: prediction.probabilities['Sleep Apnea'] * 100 }
  ];

  const getRiskBadge = (risk: string) => {
    const colors: Record<string, string> = {
      'Very High': 'bg-red-500/20 text-red-400 border-red-500/50',
      'High': 'bg-orange-500/20 text-orange-400 border-orange-500/50',
      'Medium': 'bg-yellow-500/20 text-yellow-400 border-yellow-500/50',
      'Low': 'bg-green-500/20 text-green-400 border-green-500/50'
    };
    return colors[risk] || colors['Medium'];
  };

  const getPredictionIcon = () => {
    if (prediction.prediction === 'Insomnia') return <AlertTriangle className="w-16 h-16 text-yellow-400" />;
    if (prediction.prediction === 'Sleep Apnea') return <Activity className="w-16 h-16 text-red-400" />;
    return <CheckCircle className="w-16 h-16 text-green-400" />;
  };

  return (
    <div className="space-y-6 animate-slide-up">
      {/* Back Button */}
      <button
        onClick={onNewPrediction}
        className="flex items-center gap-2 text-white/60 hover:text-white transition-colors"
      >
        <ArrowLeft className="w-5 h-5" />
        New Assessment
      </button>

      {/* Main Result Card */}
      <div className="glass-card p-8">
        <div className="flex flex-col lg:flex-row gap-8">
          {/* Prediction Result */}
          <div className="flex-1 text-center">
            <div className="inline-flex items-center justify-center w-24 h-24 rounded-full bg-white/5 mb-6 glow-cyan">
              {getPredictionIcon()}
            </div>
            <h2 className="text-4xl font-bold mb-2 gradient-text">
              {prediction.prediction}
            </h2>
            <div className="flex items-center justify-center gap-4 mb-4">
              <span className={`px-4 py-1 rounded-full border ${getRiskBadge(prediction.risk_level)}`}>
                {prediction.risk_level} Risk
              </span>
              <span className="text-white/60">|</span>
              <span className="text-2xl font-bold text-[#00f5ff]">
                {prediction.confidence.toFixed(1)}%
              </span>
            </div>
            <p className="text-white/60">Confidence Score</p>
          </div>

          {/* Probability Chart */}
          <div className="flex-1">
            <h3 className="text-lg font-semibold mb-4 flex items-center gap-2">
              <Target className="w-5 h-5 text-[#bf00ff]" />
              Probability Distribution
            </h3>
            <div className="h-64">
              <ResponsiveContainer width="100%" height="100%">
                <PieChart>
                  <Pie
                    data={pieData}
                    cx="50%"
                    cy="50%"
                    innerRadius={60}
                    outerRadius={80}
                    paddingAngle={5}
                    dataKey="value"
                  >
                    {pieData.map((entry, index) => (
                      <Cell 
                        key={`cell-${index}`} 
                        fill={PREDICTION_COLORS[entry.name]} 
                        stroke="rgba(255,255,255,0.2)"
                        strokeWidth={2}
                      />
                    ))}
                  </Pie>
                  <Tooltip
                    contentStyle={{
                      backgroundColor: 'rgba(30, 41, 59, 0.9)',
                      border: '1px solid rgba(255, 255, 255, 0.2)',
                      borderRadius: '8px',
                      color: '#fff'
                    }}
                    formatter={(value: number) => [`${value.toFixed(1)}%`, 'Probability']}
                  />
                </PieChart>
              </ResponsiveContainer>
            </div>
            <div className="flex justify-center gap-6 mt-4">
              {pieData.map((item) => (
                <div key={item.name} className="flex items-center gap-2">
                  <div 
                    className="w-3 h-3 rounded-full" 
                    style={{ backgroundColor: PREDICTION_COLORS[item.name] }}
                  />
                  <span className="text-sm text-white/80">
                    {item.name}: {item.value.toFixed(1)}%
                  </span>
                </div>
              ))}
            </div>
          </div>
        </div>
      </div>

      {/* Bar Chart Comparison */}
      <div className="glass-card p-6">
        <h3 className="text-lg font-semibold mb-4 flex items-center gap-2">
          <Activity className="w-5 h-5 text-[#00f5ff]" />
          Class Comparison
        </h3>
        <div className="h-48">
          <ResponsiveContainer width="100%" height="100%">
            <BarChart data={pieData} layout="vertical">
              <XAxis type="number" domain={[0, 100]} stroke="rgba(255,255,255,0.5)" />
              <YAxis type="category" dataKey="name" stroke="rgba(255,255,255,0.5)" width={100} />
              <Tooltip
                contentStyle={{
                  backgroundColor: 'rgba(30, 41, 59, 0.9)',
                  border: '1px solid rgba(255, 255, 255, 0.2)',
                  borderRadius: '8px',
                  color: '#fff'
                }}
                formatter={(value: number) => [`${value.toFixed(1)}%`, 'Probability']}
              />
              <Bar dataKey="value" radius={[0, 4, 4, 0]}>
                {pieData.map((entry, index) => (
                  <Cell key={`cell-${index}`} fill={PREDICTION_COLORS[entry.name]} />
                ))}
              </Bar>
            </BarChart>
          </ResponsiveContainer>
        </div>
      </div>

      {/* Recommendations */}
      <div className="glass-card p-6">
        <h3 className="text-lg font-semibold mb-4 flex items-center gap-2">
          <MessageSquare className="w-5 h-5 text-[#ff00aa]" />
          Personalized Recommendations
        </h3>
        <div className="space-y-3">
          {prediction.recommendations.map((rec, index) => (
            <div 
              key={index}
              className="flex items-start gap-3 p-3 rounded-lg bg-white/5 hover:bg-white/10 transition-colors"
            >
              <div className="w-6 h-6 rounded-full bg-[#00f5ff]/20 flex items-center justify-center flex-shrink-0 mt-0.5">
                <span className="text-xs text-[#00f5ff] font-bold">{index + 1}</span>
              </div>
              <p className="text-white/80">{rec}</p>
            </div>
          ))}
        </div>
      </div>

      {/* Model Info */}
      <div className="glass-card p-4 flex items-center justify-between text-sm text-white/50">
        <div className="flex items-center gap-2">
          <Brain className="w-4 h-4" />
          <span>Model: {prediction.model_version}</span>
        </div>
        <div className="flex items-center gap-2">
          <Info className="w-4 h-4" />
          <span>7-Model Ensemble</span>
        </div>
      </div>
    </div>
  );
}
