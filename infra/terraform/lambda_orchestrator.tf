# Placeholder for EventBridge + Lambda orchestration that starts/stops trainer EC2.

variable "retrain_cron_utc" {
  type    = string
  default = "cron(0 17 ? * SAT *)"
}
