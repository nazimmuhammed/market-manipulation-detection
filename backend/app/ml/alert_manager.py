"""
AlertManager - generates an alert when the risk level is HIGH or CRITICAL,
stores it in the alerts table and triggers the automatic email notification.
"""
from app.notifications import notify_authorized_person

SCENARIO_TO_ALERT = {
    "pump_and_dump": "Pump & Dump",
    "insider_trading": "Insider Trading",
    "spoofing": "Spoofing",
    "layering": "Layering",
}


class AlertManager:
    ALERT_LEVELS = ("HIGH", "CRITICAL")

    def generate_alert(self, risk_level, scenario=None):
        if risk_level not in self.ALERT_LEVELS:
            return None
        return SCENARIO_TO_ALERT.get(scenario, "Statistical Anomaly")

    def store_alert(self, conn, result, notify=True):
        cur = conn.cursor()
        cur.execute("""
            INSERT INTO alerts (ticker, alert_type, risk_level, composite_score, temporal_score,
                sentiment_score, network_score, lstm_score, vwap_score, volume_z_score, alert_timestamp)
            VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s)
            RETURNING alert_id
        """, (result["ticker"], result["alert_type"], result["risk"], result["composite"], result["temporal"],
              result["sentiment"], result["network"], result["lstm"], result["vwap"], result["volume_z"],
              result["timestamp"]))
        inserted = cur.fetchone()
        if not inserted:
            return None
        alert_id = inserted[0]
        if notify:
            notify_authorized_person(alert_id, result["ticker"], result["alert_type"], result["risk"],
                                     result["composite"], conn=conn)
        return alert_id


alert_manager = AlertManager()