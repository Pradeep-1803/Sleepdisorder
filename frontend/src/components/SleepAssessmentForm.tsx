import { useState } from 'react';
import { User, Calendar, Briefcase, Moon, Star, Activity, Heart, Scale, Footprints, Wind, Loader2 } from 'lucide-react';
import { PredictionRequest } from '../types/api';

interface Props {
  onSubmit: (data: PredictionRequest) => void;
  isLoading: boolean;
}

const OCCUPATIONS = [
  'Accountant', 'Doctor', 'Engineer', 'Lawyer', 'Manager',
  'Nurse', 'Sales Representative', 'Software Engineer', 'Teacher', 'Technician', 'Other'
];

const BMI_CATEGORIES = ['Normal', 'Overweight', 'Obese'];
const GENDERS = ['Male', 'Female'];

export default function SleepAssessmentForm({ onSubmit, isLoading }: Props) {
  const [formData, setFormData] = useState({
    gender: 'Male',
    age: 30,
    occupation: 'Software Engineer',
    sleep_duration: 7,
    quality_of_sleep: 7,
    physical_activity_level: 30,
    stress_level: 5,
    bmi_category: 'Normal',
    heart_rate: 70,
    daily_steps: 5000,
    blood_pressure: '120/80'
  });

  const handleChange = (e: React.ChangeEvent<HTMLInputElement | HTMLSelectElement>) => {
    const { name, value } = e.target;
    
    // Fields that should remain as strings
    const stringFields = ['gender', 'occupation', 'bmi_category', 'blood_pressure'];
    
    setFormData(prev => ({
      ...prev,
      [name]: stringFields.includes(name) ? value : Number(value)
    }));
  };

  const handleSubmit = (e: React.FormEvent) => {
    e.preventDefault();
    onSubmit(formData as PredictionRequest);
  };

  const inputClass = "glass-input";
  const labelClass = "block text-sm font-medium text-white/80 mb-2";

  return (
    <form onSubmit={handleSubmit} className="glass-card p-8">
      <h2 className="text-2xl font-bold gradient-text mb-6">Sleep Assessment</h2>
      
      <div className="space-y-6">
        {/* Personal Info Row */}
        <div className="grid md:grid-cols-3 gap-4">
          <div>
            <label className={labelClass}>
              <span className="flex items-center gap-2">
                <User className="w-4 h-4" /> Gender
              </span>
            </label>
            <select
              name="gender"
              value={formData.gender}
              onChange={handleChange}
              className="glass-select"
            >
              {GENDERS.map(g => <option key={g} value={g}>{g}</option>)}
            </select>
          </div>
          
          <div>
            <label className={labelClass}>
              <span className="flex items-center gap-2">
                <Calendar className="w-4 h-4" /> Age
              </span>
            </label>
            <input
              type="number"
              name="age"
              min="18"
              max="80"
              value={formData.age}
              onChange={handleChange}
              className={inputClass}
            />
          </div>
          
          <div>
            <label className={labelClass}>
              <span className="flex items-center gap-2">
                <Briefcase className="w-4 h-4" /> Occupation
              </span>
            </label>
            <select
              name="occupation"
              value={formData.occupation}
              onChange={handleChange}
              className="glass-select"
            >
              {OCCUPATIONS.map(o => <option key={o} value={o}>{o}</option>)}
            </select>
          </div>
        </div>

        {/* Sleep Info Row */}
        <div className="grid md:grid-cols-2 gap-4">
          <div>
            <label className={labelClass}>
              <span className="flex items-center gap-2">
                <Moon className="w-4 h-4" /> Sleep Duration (hours)
              </span>
            </label>
            <input
              type="number"
              name="sleep_duration"
              min="1"
              max="12"
              step="0.5"
              value={formData.sleep_duration}
              onChange={handleChange}
              className={inputClass}
            />
            <div className="mt-2">
              <input
                type="range"
                name="sleep_duration_slider"
                min="1"
                max="12"
                step="0.5"
                value={formData.sleep_duration}
                onChange={handleChange}
                className="w-full"
              />
              <div className="flex justify-between text-xs text-white/40 mt-1">
                <span>1h</span>
                <span>12h</span>
              </div>
            </div>
          </div>
          
          <div>
            <label className={labelClass}>
              <span className="flex items-center gap-2">
                <Star className="w-4 h-4" /> Quality of Sleep (1-10)
              </span>
            </label>
            <input
              type="number"
              name="quality_of_sleep"
              min="1"
              max="10"
              value={formData.quality_of_sleep}
              onChange={handleChange}
              className={inputClass}
            />
            <div className="mt-2">
              <input
                type="range"
                name="quality_slider"
                min="1"
                max="10"
                value={formData.quality_of_sleep}
                onChange={(e) => setFormData(prev => ({ ...prev, quality_of_sleep: Number(e.target.value) }))}
                className="w-full"
              />
              <div className="flex justify-between text-xs text-white/40 mt-1">
                <span>Poor</span>
                <span>Excellent</span>
              </div>
            </div>
          </div>
        </div>

        {/* Activity & Stress */}
        <div className="grid md:grid-cols-2 gap-4">
          <div>
            <label className={labelClass}>
              <span className="flex items-center gap-2">
                <Activity className="w-4 h-4" /> Physical Activity (min/day)
              </span>
            </label>
            <input
              type="number"
              name="physical_activity_level"
              min="0"
              max="180"
              value={formData.physical_activity_level}
              onChange={handleChange}
              className={inputClass}
            />
          </div>
          
          <div>
            <label className={labelClass}>
              <span className="flex items-center gap-2">
                <Heart className="w-4 h-4" /> Stress Level (1-10)
              </span>
            </label>
            <input
              type="number"
              name="stress_level"
              min="1"
              max="10"
              value={formData.stress_level}
              onChange={handleChange}
              className={inputClass}
            />
            <div className="mt-2">
              <input
                type="range"
                name="stress_slider"
                min="1"
                max="10"
                value={formData.stress_level}
                onChange={(e) => setFormData(prev => ({ ...prev, stress_level: Number(e.target.value) }))}
                className="w-full"
              />
              <div className="flex justify-between text-xs text-white/40 mt-1">
                <span>Low</span>
                <span>High</span>
              </div>
            </div>
          </div>
        </div>

        {/* Health Metrics */}
        <div className="grid md:grid-cols-3 gap-4">
          <div>
            <label className={labelClass}>
              <span className="flex items-center gap-2">
                <Scale className="w-4 h-4" /> BMI Category
              </span>
            </label>
            <select
              name="bmi_category"
              value={formData.bmi_category}
              onChange={handleChange}
              className="glass-select"
            >
              {BMI_CATEGORIES.map(b => <option key={b} value={b}>{b}</option>)}
            </select>
          </div>
          
          <div>
            <label className={labelClass}>
              <span className="flex items-center gap-2">
                <Heart className="w-4 h-4" /> Heart Rate (bpm)
              </span>
            </label>
            <input
              type="number"
              name="heart_rate"
              min="40"
              max="140"
              value={formData.heart_rate}
              onChange={handleChange}
              className={inputClass}
            />
          </div>
          
          <div>
            <label className={labelClass}>
              <span className="flex items-center gap-2">
                <Footprints className="w-4 h-4" /> Daily Steps
              </span>
            </label>
            <input
              type="number"
              name="daily_steps"
              min="0"
              max="30000"
              value={formData.daily_steps}
              onChange={handleChange}
              className={inputClass}
            />
          </div>
        </div>

        {/* Blood Pressure */}
        <div>
          <label className={labelClass}>
            <span className="flex items-center gap-2">
              <Wind className="w-4 h-4" /> Blood Pressure (systolic/diastolic)
            </span>
          </label>
          <input
            type="text"
            name="blood_pressure"
            placeholder="120/80"
            value={formData.blood_pressure}
            onChange={handleChange}
            className={inputClass}
            pattern="^\d{2,3}/\d{2,3}$"
          />
          <p className="text-xs text-white/40 mt-1">Format: systolic/diastolic (e.g., 120/80)</p>
        </div>

        {/* Submit Button */}
        <button
          type="submit"
          disabled={isLoading}
          className="neon-button w-full flex items-center justify-center gap-2"
        >
          {isLoading ? (
            <>
              <Loader2 className="w-5 h-5 animate-spin" />
              Analyzing...
            </>
          ) : (
            <>
              <Moon className="w-5 h-5" />
              Analyze Sleep
            </>
          )}
        </button>
      </div>
    </form>
  );
}
