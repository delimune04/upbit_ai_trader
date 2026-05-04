# Placeholder Terraform module boundary for the scheduled GPU trainer instance.

variable "trainer_instance_type" {
  type    = string
  default = "g4dn.xlarge"
}

variable "use_spot" {
  type    = bool
  default = true
}
