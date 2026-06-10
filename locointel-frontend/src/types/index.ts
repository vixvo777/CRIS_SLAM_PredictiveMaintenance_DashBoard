export type HealthStatus = "GOOD" | "WARNING" | "CRITICAL";

export interface SubsystemHealth {
  composite:  number;
  thermal:    number;
  electrical: number;
  braking:    number;
  traction:   number;
  status:     HealthStatus;
  degrading:  boolean;
}

export interface LocoOverview {
  locoid:    string;
  timestamp: string;
  latitude:  number | null;
  longitude: number | null;
  speed_kmh: number;
  health:    SubsystemHealth;
  faultnum:  number;
}

export interface LocoDetail extends LocoOverview {
  sensors: {
    battery_voltage_V:   number | null;
    max_motor_temp_C:    number | null;
    brake_pressure_bar:  number | null;
    traction_demand_pct: number | null;
    speed_kmh:           number | null;
    fault_count:         number;
    emergency_brake:     boolean;
  };
}

export interface HealthTrendPoint {
  timestamp:  string;
  composite:  number | null;
  thermal:    number | null;
  electrical: number | null;
  braking:    number | null;
  traction:   number | null;
  status:     HealthStatus;
}

export interface RoutePoint {
  lat:       number;
  lng:       number;
  speed:     number;
  timestamp: string;
}

export interface FaultRecord {
  fault_id:       string;
  locoid:         string;
  fault_text:     string;
  fault_category: string;
  fault_time:     string;
  processor_id:   string;
}

export interface FleetSummary {
  total_locos:   number;
  status_counts: { GOOD: number; WARNING: number; CRITICAL: number };
  last_updated:  string | null;
}

export interface AnomalyEvent {
  locoid:         string;
  timestamp:      string;
  sensor:         string;
  sensor_label:   string;
  anomaly_score:  number;
  actual_value:   number;
  expected_value: number;
  subsystem:      string;
  severity:       "LOW" | "MEDIUM" | "HIGH";
}

export interface AnomalyTimelinePoint {
  timestamp:     string;
  anomaly_score: number;
  subsystem_scores: { thermal: number; electrical: number; braking: number; traction: number };
}

export interface SensorAnomalyPoint {
  timestamp:     string;
  actual:        number;
  reconstructed: number;
  error:         number;
  is_anomaly:    boolean;
}

export interface FleetAnomalySummary {
  locoid:            string;
  max_anomaly_score: number;
  anomaly_count_24h: number;
  top_sensor:        string;
  top_subsystem:     string;
}
