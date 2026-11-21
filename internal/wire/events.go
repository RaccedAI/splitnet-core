package wire

import "time"

// Event kinds.
const (
	EvConsumerJoined   = "consumer_joined"
	EvConsumerLeft     = "consumer_left"
	EvServerJoined     = "server_joined"
	EvServerLeft       = "server_left"
	EvRequestPending   = "request_pending"
	EvRequestApproved  = "request_approved"
	EvRequestDenied    = "request_denied"
	EvRequestExpired   = "request_expired"
	EvDownloadStarted  = "download_started"
	EvDownloadProgress = "download_progress"
	EvDownloadDone     = "download_done"
	EvDownloadFailed   = "download_failed"
	EvSessionStarted   = "session_started"
	EvSessionEnded     = "session_ended"
	EvSplitComplete    = "split_complete"
	EvSplitIncomplete  = "split_incomplete"
)

// Event is one thing that happened on the bridge. Only the fields that apply to its Kind are set.
type Event struct {
	Seq      uint64    `json:"seq"`
	Time     time.Time `json:"time"`
	Kind     string    `json:"kind"`
	Model    string    `json:"model,omitempty"`
	Layers   Range     `json:"layers,omitzero"`
	Consumer string    `json:"consumer,omitempty"`
	Key      string    `json:"key,omitempty"`
	Host     string    `json:"host,omitempty"`
	Role     string    `json:"role,omitempty"`
	Session  string    `json:"session,omitempty"`
	Download string    `json:"download,omitempty"`
	File     string    `json:"file,omitempty"`
	Bytes    int64     `json:"bytes,omitempty"`
	Total    int64     `json:"total,omitempty"`
	Msg      string    `json:"msg,omitempty"`
}
