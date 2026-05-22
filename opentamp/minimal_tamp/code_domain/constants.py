"""Action names and observation vector layout constants for the code domain."""

ACTION_LOCALIZE = "localize"
ACTION_REPAIR = "repair"
ACTION_VALIDATE = "validate"

ALL_ACTIONS = (ACTION_LOCALIZE, ACTION_REPAIR, ACTION_VALIDATE)

ACTION_TYPE_IDX = {
    ACTION_LOCALIZE: 0,
    ACTION_REPAIR: 1,
    ACTION_VALIDATE: 2,
}
